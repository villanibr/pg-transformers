# Running in production

Three things to set up before an application uses the models: which database
users may do what, how connections are shared, and how to remove a model you no
longer need. The examples use the model `all-minilm`, a database `app` and an
application that connects as `website`.

## Who may use the models

The role that ran `pg-transformers load` owns the models. Do not let the
application connect as that role or as a superuser. Any other role can use the
models once it may read their tables, and it cannot change or delete them:

```sql
create role pgt_user nologin;
grant select on pgt_model, pgt_vocab, pgt_word, pgt_rest to pgt_user;

grant pgt_user to website;    -- repeat for each role that embeds
```

`website` can now call `pgt_embed`, `pgt_chunks` and `pgt_tokenize`. It gets
"permission denied" when it tries to write to or delete from these tables, and
only the owner can replace the functions. It still needs its own rights on your
tables, as always. A role that only writes texts also needs `pgt_user` if a
trigger computes the embeddings, because the trigger runs with the rights of
that role.

Loading a model again or upgrading keeps these rights.

PostgreSQL lets every role run new functions. If your database takes that right
away, give it back for these:

```sql
grant execute on function pgt_embed(text, text), pgt_embed_ids(text, int[]),
  pgt_chunks(text, text, int, int, text), pgt_tokenize(text, text),
  pgt_tok_wordpiece(text, text), pgt_tok_spm(text, text), pgt_load(text, text),
  pgt_load_chunk(bytea, text), pgt_parse_vocab(text) to pgt_user;
```

## Connections that switch roles

Skip this section unless your application runs `SET ROLE` after it connects, as
PostgREST and Supabase do. plv8 keeps separate data for each role, so a
connection that serves three roles loads the model three times and needs three
times the memory.

To share one copy, let the functions run with the rights of their owner. The
roles then need no access to the tables:

```sql
alter function pgt_embed(text, text) security definer;
alter function pgt_chunks(text, text, int, int, text) security definer;
alter function pgt_tokenize(text, text) security definer;

revoke execute on function pgt_embed(text, text),
  pgt_chunks(text, text, int, int, text), pgt_tokenize(text, text) from public;
grant execute on function pgt_embed(text, text),
  pgt_chunks(text, text, int, int, text), pgt_tokenize(text, text) to pgt_user;
```

Loading a model again or upgrading keeps this too.

## Sharing connections

Every connection that embeds holds its own copy of the model. The first call on a
connection loads it, which takes from a fraction of a second to several seconds.
Later calls on the same connection are fast. So use few connections, keep them
open, and let a pooler share them.

First decide how many. The limit is the smaller of these two:

- memory: what the server can spare, divided by the RAM of the model in the
  [benchmarks](../README.md#benchmarks). With 4 GB to spare, `bge-m3-int8`
  (0.85 GB) allows 4 connections, and `bge-m3` (2.5 GB) allows 1. If the server
  runs out of memory, Linux can kill a session, and PostgreSQL then restarts and
  disconnects everybody;
- cores: each call keeps one core busy, so more connections than cores do not
  embed more.

Count every connection that embeds, not only the ones that search: a trigger that
computes embeddings loads the model in the connection that writes.

### pgbouncer

Give the connections that embed a pool of their own. The other queries of the
application then cannot spread the model over more connections:

```ini
[databases]
app        = host=db.internal dbname=app
app_search = host=db.internal dbname=app pool_size=4 connect_query='select pgt_embed(''all-minilm'', ''warm up'') is not null'

[pgbouncer]
pool_mode = transaction
; do not close idle connections: they hold the model
server_idle_timeout = 0
; replace a connection after a day, not after an hour
server_lifetime = 86400
; must be longer than connect_query takes
server_connect_timeout = 60
```

The application connects to `app_search` to search and to write texts that a
trigger embeds, and to `app` for everything else.

- `pool_mode = transaction` shares best: four connections can serve hundreds of
  clients that search now and then. `session` works too, but there each client
  keeps a connection until it disconnects. The `DISCARD ALL` that pgbouncer sends
  between clients in that mode does not unload the model.
- `connect_query` loads the model before the connection serves anyone, so no user
  waits for it. Keep the `is not null`: pgbouncer waits forever when this query
  returns more than about 4,000 characters, and an embedding does. Measure it with `\timing` in a new `psql` session. If it takes
  longer than `server_connect_timeout` (15 seconds by default), pgbouncer closes
  the connection and tries again, forever, and nobody is served.
- If `connect_query` fails, pgbouncer writes the error to its log and uses the
  connection anyway. The first search then shows the same error.
- `pool_size` is per database user. If several users connect to `app_search`,
  also set `max_db_connections=4` on that line.
- A `statement_timeout` shorter than the load stops it every time. Set it above
  the load time for this role.

Do not run a backfill through this pool: it would keep the connections busy for
hours. Connect to PostgreSQL directly, and count those sessions in the memory.

After you load a new version of a model, open connections keep the old one. Tell
pgbouncer to replace them, in its admin console:

```
RECONNECT app_search;
```

Tested with pgbouncer 1.26.2.

### RDS Proxy and application pools

We have not tested RDS Proxy. According to its documentation, read in December
2026, it shares connections per transaction, and calling a function does not
prevent that. Two settings matter here:

- `MaxConnectionsPercent` limits the connections to the database. Any of them can
  end up with a copy of the model, so choose it from the memory, as above.
- A statement larger than 16 KB
  [pins](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/rds-proxy-pinning.html)
  the connection to its client until the client disconnects. Inserting a long
  document does that.

A pool inside the application (HikariCP, SQLAlchemy, `psycopg_pool`) follows the
same rules: a small pool of its own for the queries that embed, a long maximum
lifetime, and a first query that loads the model. Every application server has its
own pool, so multiply by the number of servers.

## Removing a model

List the installed models and their size:

```sql
select key, pg_size_pretty(sum(octet_length(chunk))) as weights
from (select key, chunk from pgt_word union all select key, chunk from pgt_rest) t
group by key order by key;
```

First find what still uses the model. This lists functions, procedures and views
in the database. Look for the key in your application and in the `connect_query`
of the pooler too:

```sql
select oid::regprocedure::text as used_by from pg_proc
where case when prokind in ('f', 'p') then pg_get_functiondef(oid) end like '%''all-minilm''%'
union all
select oid::regclass::text from pg_class
where relkind in ('v', 'm') and pg_get_viewdef(oid) like '%''all-minilm''%';
```

Embeddings that you stored stay in your tables, but without the model you cannot
search them: vectors of different models do not compare. So first
[fill a column with the new model](../README.md#search-over-your-own-table) and
move the searches to it.

Then remove the model, as the role that owns the tables:

```sql
begin;
delete from pgt_model where key = 'all-minilm';
delete from pgt_vocab where key = 'all-minilm';
delete from pgt_word where key = 'all-minilm';
delete from pgt_rest where key = 'all-minilm';
commit;
```

The other models are not affected. Two things are left:

- **Memory.** A connection that had loaded the model keeps it, and still answers
  with it, until it reconnects. Recycle the pool (`RECONNECT` in pgbouncer).
  New connections get the error "no model 'all-minilm' in pgt_model".
- **Disk.** Autovacuum makes the space available for the next model you load, but
  does not give it back to the operating system. This does:

  ```sql
  vacuum full pgt_word, pgt_rest;
  select pg_size_pretty(pg_total_relation_size('pgt_word') + pg_total_relation_size('pgt_rest'));
  ```

  It locks these tables while it copies the models that remain, and needs disk
  space for that copy. Connections that have already loaded their model keep
  working. Others wait until it is done. If the size did not go down, a
  transaction that was open at that moment (yours or one of autovacuum) still
  needed the old rows: run it again later.
