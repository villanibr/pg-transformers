# Upgrading a database from 0.3 or older

0.4 changes the kernels, the tokenizer data and the SQL functions together,
so every model has to be exported and loaded again. Some stored embeddings
have to be recomputed too.

## What changed

- The kernels no longer depend on the Rust version that built them. With
  releases up to 0.3.3, a kernel built by Rust 1.97 or later could load
  without an error and return wrong embeddings: Rust stopped exporting a
  symbol (`__heap_base`), and the loader then wrote the word table over other
  weights.
- The tokenizers follow the HuggingFace fast tokenizer in cases where they
  used to differ: some punctuation, symbols, control characters and scripts,
  decomposed accents (a letter plus a combining mark), and special tokens such
  as `[SEP]` or `<s>` written in the text.
- `pgt_load` compares everything it reads with the sha256 recorded when the
  model was loaded, and raises an error on a difference. It then embeds two or
  three short texts and raises an error when their token ids or embeddings are
  wrong. The checksums make the first call of a session slower: about 0.5 s
  more for `bge-m3` and 0.05 s for the small models on a laptop.
- `export` records the sha256 of the files it writes, and `load` refuses files
  that changed since.
- A cancel or `statement_timeout` during `pgt_load` no longer crashes the
  server. With older releases, the next call in that session could end every
  session of the server.
- `pgt_embed_ids` raises an error on NULL, an empty array, ids outside the
  vocabulary, and more ids than the model takes. It used to cut long arrays
  silently. `pgt_embed` still shortens long texts, as HuggingFace does.
- Models are stored in format 2. The new functions refuse models stored by
  older releases and ask you to export and load them again.

## 1. Before the upgrade

List the models in the database, and check their kernels:

```sql
select key, position('__heap_base'::bytea in wasm) > 0 as kernel_ok,
       position('__heap_base'::bytea in wasm_relaxed) > 0 as relaxed_kernel_ok
from pgt_model order by key;
```

Before 0.3 there is no `wasm_relaxed` column; leave out that line and the comma
before it. An empty
`relaxed_kernel_ok` means that no such kernel is stored.

`false` means that the stored kernel lacks the symbol. Releases up to 0.3.3
compute wrong embeddings with it, except for the last commits before 0.4,
which raise an error instead. `true` covers only the kernel stored
now. It says nothing about a kernel that was there when you computed older
embeddings.

If you plan to recompute only the texts whose tokens change (see step 4), save
the current token ids now, while the old functions are still there. For a
table `docs` with columns `id` and `body`, embedded with `all-minilm`:

```sql
create table docs_tokens_before as
select id, pgt_tokenize('all-minilm', body) as ids from docs
where body is not null;
```

## 2. Export and load

```sh
git pull
pip install -e '.[export]'
kernel/build.sh all-minilm bge-m3
pg-transformers export all-minilm bge-m3
pg-transformers load all-minilm bge-m3     # every installed model, in one command
pg-transformers verify all-minilm
pg-transformers verify bge-m3
```

`load` runs in one transaction. If anything fails, the database keeps the old
functions and models, and they still work. Until the commit the old and the
new weights are both on disk, so have free space for a second copy. Weights that
are identical to the stored ones are not written again. With `--skip-weights`,
`load` stops with an error instead of writing weights.

0.4 adds two functions that `pgt_load` calls, `pgt_parse_vocab` and
`pgt_load_chunk`. `load` lets every role that can run `pgt_load` run them too.
Functions that you made `SECURITY DEFINER` stay so. Each function now has a
fixed `search_path`, which replaces one that you set.

The SQL functions are shared by all models in the database. If you leave out
an installed model, `load` stops and lists it. `--allow-stale-models` loads
anyway; the models it lists then raise an error on every call until you load
them again.

## 3. Reconnect sessions

Reconnect the sessions that use the models, or recycle the connection pool.
The new functions do not use what a session loaded with the old ones: a
session that stays open drops its old models and loads the new one on its next
call. A call that is running at the moment of the upgrade can fail with "the
pg-transformers functions were replaced while this call was running". Run it
again.

This is different when you load a model again later, with 0.4 already
installed: an open session keeps the copy it has until it reconnects or calls
`pgt_load('<key>')`.

## 4. Recompute embeddings

Recompute **all** stored embeddings of a model if any of these is true:

- you do not know that **every** kernel that ever computed some of them exported
  `__heap_base`. Kernels built by Rust older than 1.97 did, and so did those
  from versions of this repository that ask the linker for it. The check in
  step 1 covers only the kernels stored now, not earlier ones;
- it is an int8 model, and release 0.3.0 ran it on an x86 server with plv8
  3.2 or later, or a later release did because you called `pgt_load` with the
  flavor `relaxed`. V8 compiled that kernel wrongly there, and the first calls
  of each session could return wrong embeddings;
- the weights changed. Before 0.4.1, `export` downloaded whatever version of the
  model HuggingFace had that day; now `models.toml` fixes it. If `load --skip-weights` succeeds, the weights are still the
  ones you had.

If none of them is true, only the texts whose token ids changed need it.
Compare with the table saved in step 1:

```sql
select d.id
from docs d left join docs_tokens_before b using (id)
where d.body is not null
  and b.ids is distinct from pgt_tokenize('all-minilm', d.body);
```

The query also lists rows added since you saved the ids. If you did not save
them, recompute everything. Drop `docs_tokens_before` when you are done.

For `bge-m3` and `bge-m3-int8`, recompute also what you embedded by calling
`pgt_embed_ids` with arrays that contain id 1 (`<pad>`): older kernels numbered
the tokens after it wrongly.

Query embeddings need no work, unless your application caches them.
