# pg-transformers

Sentence embeddings inside [PostgreSQL](https://www.postgresql.org/): turn
text into vectors with plain SQL, next to the data it describes.

An embedding is a vector of numbers that captures what a text means:
similar meaning, similar vectors. Stored in a
[pgvector](https://github.com/pgvector/pgvector) column, embeddings give
you semantic search, RAG retrieval, recommendations and deduplication
without leaving SQL. Producing them normally takes a Python service or an
external embedding API; pg-transformers computes them inside the database
itself.

It needs nothing but [plv8](https://plv8.github.io/), the PostgreSQL
extension that embeds [V8](https://v8.dev/), the JavaScript engine behind
Chrome and Node. The models are transformer encoders compiled from Rust to
[WebAssembly](https://webassembly.org/) (a portable binary format V8 runs
safely), model weights live in regular tables, and tokenizers are plain
plv8 JavaScript. Nothing native gets installed, so it works on managed
PostgreSQL where you cannot install anything: AWS Aurora and RDS (verified;
plv8 is on the [supported-extensions list](https://docs.aws.amazon.com/AmazonRDS/latest/PostgreSQLReleaseNotes/postgresql-extensions.html)),
and any other offering whose extension allow-list includes plv8.

```sql
select pgt_embed('bge-m3', 'The contract was terminated for cause.');
-- float4[1024], unit length, identical to the model's native output

-- with pgvector: top 5 most similar contracts, no services involved
select id from contracts
order by embedding <=> (select pgt_embed('bge-m3', 'early termination')::vector)
limit 5;
```

Keep the `(select ...)` around `pgt_embed` in a search. It makes PostgreSQL
compute the query embedding once. Without it, a query that does not use the
index runs the model again for every row.

The goal is convenience, not throughput: text is embedded where it already
lives, in SQL, with no ETL pipeline, no embedding service to deploy, and no
GPU to operate. A native runtime on a dedicated machine will always be
faster; the benchmarks below measure by exactly how much, so you can decide
whether the simpler architecture is fast enough for your workload.

Embeddings are faithful to the original models: every registered fp32 model
reproduces the output of its [Hugging Face](https://huggingface.co) /
PyTorch original at cosine 1.000000 (a cosine similarity of 1.0 means the
vectors point the same way, which is the comparison retrieval ranking is
built on) with exact tokenizer id match, verified on a multilingual
reference corpus plus an adversarial Unicode suite (emoji, CJK, zero-width
and bidi characters, ligatures). `pg-transformers verify` compares your
database with the reference corpus; the Unicode suite is in `tests/`. In each session `pgt_load` checks everything it reads
against the sha256 recorded when the model was loaded, and then runs a
self-test on two or three short texts: their token ids must equal
HuggingFace's and their embeddings must match PyTorch's. If either check
fails it raises an error and the model cannot be used. The self-test covers
only those texts; `verify` covers the whole corpus. Each model also has an
int8 variant (weights compressed to 8-bit integers) that trades exact parity
(worst cosine on the corpus 0.9959; `load` and `verify` refuse a model below
0.995) for a 3x smaller memory footprint and the
highest throughput of the set, up to 1.8x fp32; the benchmarks below have the
numbers.

## Models

All six registered models are ported and verified end to end in-DB:

| Key | Base model | Params | Dim | Max tokens | Languages | License | Tokenizer parity | Cosine vs PyTorch |
|---|---|---|---|---|---|---|---|---|
| `all-minilm` | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 22M | 384 | 256 | English | Apache-2.0 | exact (86/86) | 1.000000 |
| `serafim-100m` | [serafim-100m-ir](https://huggingface.co/PORTULAN/serafim-100m-portuguese-pt-sentence-encoder-ir) | 100M | 768 | 512 (128) | Portuguese | MIT | exact (86/86) | 1.000000 |
| `multilingual-minilm` | [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | 118M | 384 | 128 | 50+ | Apache-2.0 | exact (86/86) | 1.000000 |
| `multilingual-e5-small` | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | 118M | 384 | 512 | 94 | MIT | exact (86/86) | 1.000000 |
| `serafim-335m` | [serafim-335m-ir](https://huggingface.co/PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir) | 335M | 1024 | 512 (128) | Portuguese | MIT | exact (86/86) | 1.000000 |
| `bge-m3` | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 568M | 1024 | 512 (8192) | 100+ | MIT | exact (86/86) | 1.000000 |

`pgt_embed` ignores text after the maximum number of tokens, with no warning; see
[Long documents](#long-documents) for a way to search all of it. The
numbers in parentheses are the default limits of the original models in
sentence-transformers, where they differ (see
[Mixing with other runtimes](#mixing-with-other-runtimes)).

Measured with 0.4.0 on PostgreSQL 17 + plv8 3.2.4 (Arm) with the full test suite (`pytest
tests/`): exact token-id match on every reference text, end-to-end cosine
against [sentence-transformers](https://sbert.net) output (worst case
0.999999), and the
adversarial Unicode edge cases. Reproduce with `pg-transformers verify <key>`.

The two Serafim models are PORTULAN's sentence-encoder fine-tunes of
BERTimbau base and large (same weights lineage and vocabulary), so this is
BERTimbau in the form that produces useful sentence embeddings. Note that
`multilingual-e5-small` was trained with input prefixes: prepend
`"query: "` to search queries and `"passage: "` to documents (or
`"query: "` to both for symmetric similarity); embedding bare text degrades
its ranking quality.

Each model also has a weight-only int8 variant (same key plus `-int8`,
e.g. `serafim-335m-int8`): weights compressed to 8-bit integers, run by an
integer-arithmetic kernel. The int8 variants are the smallest and, except on
Arm with PostgreSQL 14-17, the fastest of the set; the price is that parity is no longer exact (cosine
0.9959 or more instead of 1.000000). Same tokenizer, same verify pipeline. The
measured numbers are in the benchmarks below; the quantization design is
in [docs/kernel-notes.md](docs/kernel-notes.md).

### Mixing with other runtimes

The embeddings are compatible with vectors produced by any other runtime
of the same model. The port is a faithful reimplementation, not a
retrained variant, so its vectors live in the model's original embedding
space. A common setup is to bulk-embed documents outside the database
(PyTorch or ONNX Runtime on a GPU, an embedding API serving the same
model) and use pg-transformers only at query time, or the other way
around. Four rules make it safe:

- Same base model on both sides, same weights. Never mix vectors across
  models.
- The outside pipeline must use the standard sentence-transformers
  conventions: the HF tokenizer, the model's own pooling (CLS for bge-m3,
  mean for the others), L2 normalization. The tokenizer to match is
  `AutoTokenizer` from transformers 5 or later. For `bge-m3` and
  `multilingual-e5-small`, a runtime that reads the published
  `tokenizer.json` directly gets one more token when a text ends in a space
  or a newline, and so another embedding (cosine about 0.98 on two short
  texts with `multilingual-e5-small`). Remove whitespace from the end of the
  texts on both sides, and compare the token ids of a few texts with
  `pgt_tokenize` before you mix vectors.
- Same token limit on both sides. In sentence-transformers, set
  `model.max_seq_length` to the maximum in the table above. By default the
  Serafim models read 128 tokens there and `bge-m3` 8192, while this port
  reads 512, so longer texts get different vectors: cosine 0.76 to 0.83 on 13
  reference texts of `serafim-100m`.
- Pick the wasm variant by how sensitive your ranking is. The fp32
  kernels deviate from the PyTorch vectors by about 0.1 degree (cosine
  0.999999), less than typical GPU fp16 noise; mix them freely. The int8
  kernels add up to a few degrees of noise per vector (cosine 0.9959 or more),
  which most retrieval workloads never notice, but if results hinge on
  fine distinctions or on fixed similarity thresholds, compare top-k
  overlap against the fp32 model on your own data first.

Weights are converted locally from HuggingFace by you (bring-your-own-weights);
this repository contains no model weights.

## Benchmarks

Short version: on a server core the small models embed a search query in
8-40 ms and the large ones in 0.15-0.55 seconds, and the int8 variants are the
fastest option on PostgreSQL 18 and on x86. The tables quantify that so
you can pick a model and a hardware target; the analysis after them is for
readers who want to know why.

In-DB, single core (one PostgreSQL backend), measured by `pg-transformers
verify` on its reference corpus, after warmup. Throughput is tokens
embedded per second on full-length documents (512 tokens; 256 for
all-minilm and 128 for multilingual-minilm, their maxima). Query latency
is the end-to-end time to embed
one short query (10-30 tokens), the interactive path. Cosine is the worst
case against the PyTorch original over the corpus. RAM is the measured
memory (RSS) of the PostgreSQL backend after loading the model and
embedding (weights + tokenizer data + activations); every session that
embeds holds its own copy.

There are two kernel flavors: plv8 3.2.x (PostgreSQL 18 on AWS) has
[relaxed SIMD](https://github.com/WebAssembly/relaxed-simd) (FMA, int8 dot
products); plv8 3.1.x (PostgreSQL 14-17 on AWS) runs
the baseline SIMD kernels. `pgt_load` picks per session: relaxed when the
V8 supports it, except for int8 models on x86, which run the baseline
kernel everywhere (see below). The load message says which one you got.

On a laptop (Apple M5 Max performance core, plv8 3.2.5, v0.5.0 kernels, best of
three passes). Cosine is the worse of the two flavors:

| Key | Cosine (worst) | RAM | relaxed: tok/s | query | baseline: tok/s | query |
|---|---|---|---|---|---|---|
| `all-minilm` | 1.000000 | 0.27GB | 3536 | 5.2 ms | 2565 | 7.4 ms |
| `all-minilm-int8` | 0.9964 | 0.14GB | 4895 | 3.5 ms | 2006 | 9.5 ms |
| `serafim-100m` | 1.000000 | 0.63GB | 471 | 38 ms | 327 | 54 ms |
| `serafim-100m-int8` | 0.9989 | 0.32GB | 742 | 19.8 ms | 268 | 66 ms |
| `multilingual-minilm` | 1.000000 | 0.70GB | 1966 | 9.3 ms | 1388 | 12.9 ms |
| `multilingual-minilm-int8` | 0.9993 | 0.38GB | 2826 | 5.9 ms | 1056 | 16.7 ms |
| `multilingual-e5-small` | 1.000000 | 0.75GB | 1506 | 9.2 ms | 1099 | 13.0 ms |
| `multilingual-e5-small-int8` | 0.9993 | 0.38GB | 1903 | 6.1 ms | 886 | 16.5 ms |
| `serafim-335m` | 1.000000 | 1.5GB | 122 | 151 ms | 90 | 204 ms |
| `serafim-335m-int8` | 0.9992 | 0.57GB | 219 | 68 ms | 77 | 230 ms |
| `bge-m3` | 1.000000 | 2.5GB | 122 | 143 ms | 89 | 191 ms |
| `bge-m3-int8` | 0.9959 | 0.85GB | 218 | 64 ms | 77 | 216 ms |

On server cores (EC2, PostgreSQL + plv8 in Docker, single session, v0.5.0
kernels; cells are tokens/s and ms per query). "PG 18" is plv8 3.2.5 with
the flavor `pgt_load` auto-picks; "PG 14-17" is a real plv8 3.1.10 (V8 9.7):

| Key | Graviton4 PG 18 | Graviton4 PG 14-17 | Xeon SPR PG 18 | Xeon SPR PG 14-17 |
|---|---|---|---|---|
| `all-minilm` | 1737 · 12 ms | 1245 · 18 ms | 1363 · 17 ms | 1299 · 17 ms |
| `all-minilm-int8` | 2353 · 8 ms | 895 · 23 ms | 1559 · 12 ms | 1565 · 12 ms |
| `serafim-100m` | 231 · 84 ms | 160 · 116 ms | 177 · 128 ms | 166 · 130 ms |
| `serafim-100m-int8` | 360 · 44 ms | 118 · 151 ms | 218 · 79 ms | 214 · 82 ms |
| `multilingual-minilm` | 957 · 22 ms | 672 · 32 ms | 746 · 30 ms | 682 · 32 ms |
| `multilingual-minilm-int8` | 1350 · 13 ms | 480 · 39 ms | 857 · 21 ms | 857 · 22 ms |
| `multilingual-e5-small` | 738 · 22 ms | 528 · 32 ms | 614 · 31 ms | 566 · 32 ms |
| `multilingual-e5-small-int8` | 940 · 13 ms | 400 · 39 ms | 661 · 21 ms | 675 · 22 ms |
| `serafim-335m` | 68 · 286 ms | 47 · 401 ms | 51 · 424 ms | 46 · 446 ms |
| `serafim-335m-int8` | 112 · 154 ms | 36 · 527 ms | 64 · 267 ms | 63 · 280 ms |
| `bge-m3` | 68 · 270 ms | 47 · 377 ms | 50 · 402 ms | 46 · 427 ms |
| `bge-m3-int8` | 112 · 145 ms | 35 · 491 ms | 63 · 255 ms | 62 · 262 ms |

(Graviton4 = c8g.2xlarge, Neoverse V2; Xeon SPR = c7i.2xlarge, Sapphire
Rapids Platinum 8488C.)

What the server table says:

- PostgreSQL 18 is a real upgrade on Arm. Relaxed SIMD runs the int8 models
  2.4-3.2x as fast as the baseline kernel (one SDOT per 16 columns) and the
  fp32 models about 1.4x (FMA).
- On x86 it matters little: fp32 gains 5-13%, and the int8 models run the
  baseline kernel on every PostgreSQL version.
- The int8 variants are the fastest option, with one exception: on Arm with
  PostgreSQL 14-17 the fp32 models are faster. Baseline int8 suits x86 better
  (its `i32x4.dot_i16x8_s` inner loop lowers to pmaddwd) and runs 1.7-1.8x
  faster on Sapphire Rapids than on Graviton4.

One server start on the Xeon with plv8 3.1.10 took about 3x as long for the
queries of `serafim-335m-int8` and `bge-m3-int8` (documents were normal). It
did not happen again in later starts, and we do not know the cause. The table
has the times of the repeated run.

Why int8 ignores relaxed SIMD on x86, in one line: plv8's V8 lowers the
relaxed int8 dot product poorly on x86 and its first-tier compiler
miscompiles it ([crbug.com/1484978](https://crbug.com/1484978)), so
`pgt_load` always runs int8 models on the baseline kernel there, and you
should not force `--flavor relaxed` on one. The full story, including the
u7 activation trick behind the Arm speed, is in
[docs/kernel-notes.md](docs/kernel-notes.md).

### What the wasm layer costs

Same models, same protocol, same machines, outside the database
(`bench/node_wasm.js` runs the identical wasm blobs in Node 22;
`bench/native_cpu.py` runs the fastest CPU-only native paths, single
thread). serafim-100m shown; tokens/s:

| Runtime (single core) | Graviton4 fp32 | Graviton4 int8 | Xeon SPR fp32 | Xeon SPR int8 |
|---|---|---|---|---|
| in-database (plv8 3.2.5) | 231 | 360 | 177 | 218 |
| same wasm, Node 22 | 260 | 376 | 226 | 233 |
| native, PyTorch fp32 | 893 | - | 772 | - |
| native, ONNX Runtime int8 | - | 965 | - | 2244 |

(PyTorch on Graviton4 is the figure from 0.3.3. The CPU-only build installed
this time reached 363 there.)

Two conclusions. The database layer is nearly free on the int8 kernels:
plv8 runs them within 7% of Node. The fp32 kernels run 11% (Arm) to 22% (x86)
slower under plv8 than Node, which is V8 codegen on the FMA-heavy relaxed path
(11.5 vs 12.4), not PostgreSQL overhead. The real cost is wasm itself:
128-bit SIMD and no native int8 GEMM put it at about 4x slower than native
fp32, and 3x (Arm) to 10x (SPR, where VNNI applies) slower than native
int8. That is the price of the convenience
this project exists for: running on a managed database with no native
extensions and no infrastructure beside it. In practice it matters less
than it looks: queries (the latency-critical path) are still tens of
milliseconds, documents embed once at write time, and bulk backfill scales
linearly with parallel sessions since each PostgreSQL backend runs on its
own core (budget RAM per the table above; native multi-thread numbers for
comparison are in `bench/`).

Two one-time costs to know about: the first embed of a session runs 20-30%
slower while V8 warms the wasm up to its optimizing compiler (it cannot
switch mid-call; `SET plv8.v8_flags = '--no-liftoff'` before the first
plv8 call removes the penalty entirely), and int8 models spend a moment in
`pgt_load` precomputing weight row sums.

## Prerequisites

You build the wasm kernels and convert model weights on your own machine
(bring-your-own-weights); the database only ever receives data, never
binaries. That is why a database project needs a local toolchain:

- Python 3.11+
- [Rust](https://www.rust-lang.org/) with the wasm target: install via
  [rustup](https://rustup.rs). `rust-toolchain.toml` pins the version, and
  rustup downloads it with the wasm target on the first build
- A PostgreSQL with plv8 3.1+. No server nearby? `docker compose -f
  docker/compose.yml up -d --wait` downloads and starts one (PostgreSQL 17,
  plv8 3.2.5, pgvector 1.0.0) on localhost:5432.

## Quickstart

```sh
git clone https://github.com/villanibr/pg-transformers && cd pg-transformers
pip install -e '.[export]'
export PGT_DSN="host=... port=5432 user=... dbname=..."   # connection string; or --dsn per command

# 0. can your PostgreSQL run this? (ten seconds, works on any provider)
pg-transformers probe

# 1. build the wasm kernels (baseline + relaxed-simd twin) and convert the model from HuggingFace
kernel/build.sh all-minilm
pg-transformers export all-minilm

# 2. load into the database (weights + tokenizer data) and prove parity
pg-transformers load all-minilm
pg-transformers verify all-minilm
```

`export` downloads the model from HuggingFace and writes `artifacts/`
(~90MB for all-minilm, ~2.3GB for bge-m3); `load` pushes them into the
`pgt_*` tables, so budget a few minutes for the big models. Then, in SQL:

```sql
select pgt_load('all-minilm');                  -- once per session, <1s warm
select pgt_embed('all-minilm', 'some text');    -- float4[384]
select pgt_tokenize('all-minilm', 'some text'); -- HF-identical token ids
```

`load` runs in one transaction: if it fails, the database
stays as it was. Weights load once per session and are cached in
`globalThis`; use a connection pooler (pgbouncer, RDS Proxy) so sessions live
long. [docs/production.md](docs/production.md) shows how to set one up, which
rights an application needs, and how to remove a model.

## Search over your own table

This needs [pgvector](https://github.com/pgvector/pgvector). The Docker
database from above has it. If yours is older than release 0.6.0, see
[Upgrading](#upgrading).

Take a table `contracts (id, body)` whose primary key is `id`. A trigger keeps
the embedding of every new or changed text current. Each of those writes waits
for the model.

```sql
create extension if not exists vector;
alter table contracts add column embedding vector(384);  -- the model's Dim

create function contracts_embed() returns trigger language plpgsql as $$
begin
  new.embedding := pgt_embed('all-minilm', new.body)::vector;
  return new;
end $$;
create trigger contracts_embed before insert or update of body on contracts
  for each row execute function contracts_embed();
```

Fill in the rows that already exist. This procedure commits every 50 rows, so
nothing is lost when it stops: call it again and it continues. To go faster,
call it from several sessions at the same time. Each one uses one core and
holds its own copy of the model (see RAM in the benchmarks).

```sql
create index contracts_todo on contracts (id)
  where embedding is null and body is not null;

create procedure contracts_backfill() language plpgsql as $$
begin
  loop
    update contracts set embedding = pgt_embed('all-minilm', body)::vector
    where id = any (array(select id from contracts
                          where embedding is null and body is not null
                          order by id limit 50 for update skip locked));
    exit when not found;
    commit;
  end loop;
end $$;
```

Run this statement alone, outside a transaction block, because the procedure
commits:

```sql
call contracts_backfill();
```

It skips rows that another transaction has locked at that moment. So when all
the sessions are done, run a last update, which waits for such rows and
usually finds none. Then create the search index:

```sql
update contracts set embedding = pgt_embed('all-minilm', body)::vector
where embedding is null and body is not null;

drop index contracts_todo;
create index on contracts using hnsw (embedding vector_cosine_ops);
```

And search:

```sql
select id, body from contracts
where embedding is not null
order by embedding <=> (select pgt_embed('all-minilm', 'early termination')::vector)
limit 5;
```

For searches with numbers, codes or names, see
[Searching by meaning and by words](#searching-by-meaning-and-by-words).

A NULL text gets a NULL embedding. Do not mark `pgt_embed` as `IMMUTABLE` to
use it in a generated column: PostgreSQL computes such columns again during a
restore, possibly before the model tables have their rows, and your table can
then come back empty.

## Long documents

`pgt_embed` reads only the first tokens of a text, up to the model's maximum
(512 are roughly one page). `pgt_chunks` splits a longer text into pieces that
fit, so that a search can find page 18 too:

```sql
select idx, start_pos, tokens, chunk
from contracts, pgt_chunks('all-minilm', body)
where id = 1
order by idx;
```

- It prefers to cut at the end of a paragraph, then of a sentence, a line or a
  word, as long as the piece is about half full. It cuts inside a word only if
  the word is long, like a URL.
- Each piece can repeat a little of the one before it, so that a sentence at a
  cut keeps its context: up to a tenth of the room for text. `overlap => 0`
  turns this off, and `overlap => 80` allows 80 tokens. Half of the room is the
  most.
- `start_pos` is where the piece starts in the text:
  `substr(body, start_pos, length(chunk))` is the chunk.
- `max_tokens => 64` makes smaller pieces. They are better at finding a fact that
  takes one sentence, which gets lost among the other sentences of a full piece,
  but they take more rows. In a small test (ten contracts of 90 sentences, one
  search each, four int8 models), the right contract came first in 4 to 6 of 10
  searches with 64 tokens, in 3 or 4 with the model's maximum, and in 0 or 1
  without `pgt_chunks` (`bench/chunk_sizes.py`). Try a few sizes on your own
  texts. At least 32 tokens must be left for text.
- If you put something before each piece when you embed it, say so, and there
  will be room for it. `multilingual-e5-small` needs this:
  `pgt_chunks('multilingual-e5-small', body, prefix => 'passage: ')`, and then
  `pgt_embed('multilingual-e5-small', 'passage: ' || chunk)`.
- A NULL or blank text gives no rows.

Databases loaded with 0.5.0 or older do not have the function. Load every
installed model again, in one command, to add it; the weights and your
embeddings stay as they are.

Store the pieces in a table of their own. This does for `contracts (id, body)`
what the section above did with a column:

```sql
create table contract_chunks (
  contract_id bigint not null references contracts (id) on delete cascade,
  idx         int not null,
  start_pos   int not null,
  chunk       text not null,
  embedding   vector(384) not null,      -- the model's Dim
  primary key (contract_id, idx)
);

create function contracts_chunk() returns trigger language plpgsql as $$
begin
  delete from contract_chunks where contract_id = new.id;
  insert into contract_chunks
  select new.id, idx, start_pos, chunk, pgt_embed('all-minilm', chunk)::vector
  from pgt_chunks('all-minilm', new.body);
  return null;
end $$;
create trigger contracts_chunk after insert or update of body on contracts
  for each row execute function contracts_chunk();
```

The pieces of the rows that already exist, one contract per commit. As before,
you can call it again after it stops, and from several sessions at once:

```sql
create procedure contracts_chunk_backfill(wait boolean default false) language plpgsql as $$
declare
  contract bigint;
begin
  for contract in select id from contracts order by id loop
    if wait then
      perform from contracts where id = contract for update;
    else
      perform from contracts where id = contract for update skip locked;
    end if;
    if found then
      insert into contract_chunks
      select c.id, p.idx, p.start_pos, p.chunk, pgt_embed('all-minilm', p.chunk)::vector
      from contracts c, pgt_chunks('all-minilm', c.body) p
      where c.id = contract
        and not exists (select from contract_chunks where contract_id = contract);
    end if;
    commit;
  end loop;
end $$;
```

```sql
call contracts_chunk_backfill();              -- alone, outside a transaction block
call contracts_chunk_backfill(wait => true);  -- once, when all the sessions are done
create index on contract_chunks using hnsw (embedding vector_cosine_ops);
```

The first call skips contracts that another transaction has locked at that
moment; the last one waits for them. Then search. This takes the 40 nearest
pieces (the index is approximate and can miss one) and shows the best one of each contract, for up to five contracts:

```sql
with hits as materialized (
  select contract_id, start_pos, chunk,
         embedding <=> (select pgt_embed('all-minilm', 'early termination')::vector) as distance
  from contract_chunks
  order by distance
  limit 40
), best as (
  select distinct on (contract_id) * from hits order by contract_id, distance
)
select * from best order by distance limit 5;
```

## Searching by meaning and by words

Search by meaning often misses numbers, codes and names, such as the contract
`2024/0817`. PostgreSQL's full-text search finds the number, but misses a text
that says the same thing in other words. You can run both on the table from
[Long documents](#long-documents) and merge the two lists. Write the language of
your texts instead of `english` (`portuguese`, for example) in both blocks. The
first one rewrites the table and blocks it meanwhile, so on a large table choose
a quiet moment:

```sql
alter table contract_chunks add column words tsvector
  generated always as (to_tsvector('english', chunk)) stored;
create index on contract_chunks using gin (words);
```

```sql
with search as materialized (
  select pgt_embed('all-minilm', t)::vector as embedding,
         replace(plainto_tsquery('english', t)::text, ' & ', ' | ')::tsquery as words
  from (values ('early termination 2024/0817')) as v (t)
), by_meaning as materialized (
  select contract_id, idx, embedding <=> (select embedding from search) as distance
  from contract_chunks
  where (select embedding from search) is not null
  order by distance limit 50
), by_words as materialized (
  select contract_id, idx, ts_rank(words, (select words from search)) as score
  from contract_chunks
  where words @@ (select words from search)
  order by score desc, contract_id, idx limit 50
), places as (
  select contract_id, idx, row_number() over (order by distance, contract_id, idx) as place
  from by_meaning
  union all
  select contract_id, idx, row_number() over (order by score desc, contract_id, idx)
  from by_words
)
select contract_id, start_pos, chunk
from places join contract_chunks using (contract_id, idx)
group by contract_id, idx, start_pos, chunk
order by sum(1.0 / (5 + place)) desc, contract_id, idx
limit 5;
```

Each list gives a piece `1 / (5 + place)` points, and the five pieces with the
most points win. The word search looks for any of the words, because a question
rarely has all of them in one piece.

We measured this way of merging on public texts: 2,487 searches in English and
Portuguese over contracts, official rules and questions with answers, with four
models in English, five in Portuguese and no vector index. This is how often a
right text was among the first five, as the average of the two languages:

| Search | by meaning | by words | merged |
|---|---|---|---|
| The same idea in other words | 51% | 42% | 53% |
| An exact number or name | 25% | 71% | 70% |
| Both ("termination fine in the Acme contract") | 55% | 59% | 65% |

- If your searches are only of the first kind, merging can hurt: it gained up to 9
  points with `multilingual-minilm`, and lost up to 5 with `bge-m3` and 4 with
  `serafim-335m` in Portuguese.
- The pieces had up to 400 characters, shorter than the ones `pgt_chunks` makes
  by default. The first row counts whole texts, by their best piece; the others
  count pieces.
- Half of the exact searches changed the spelling, like `lei 8443/1992` for
  `Lei 8.443/1992`. In the last row, the English questions come from
  [LegalBench-RAG](https://arxiv.org/abs/2408.10343); a language model wrote the
  Portuguese ones, and we added the name of the document to each.
- We chose this version after seeing the results of a similar one, which gave
  rare words more weight. That one was planned before the test and did 1 point
  better on average, but needs a table of word counts. In Portuguese searches
  of the last kind it did no better than its word search alone (86.8% and 87.0%);
  this one got 83.0%, and its word search 80.9%.
- With the vector index, the merged search found 1 to 4 points less in the last
  two rows (one model per language).
- Put the title of the document in its pieces. A piece from page 18 seldom says
  which contract it belongs to. Without titles, the last row dropped from 65% to
  36%; its searches always name the document. If `contracts` has a `title`,
  change the trigger function and the backfill of the last section: pass
  `prefix => coalesce(title || E'\n', '')` to `pgt_chunks`, and store and embed
  `coalesce(title || E'\n', '') || chunk`. Let the trigger fire on
  `update of body, title`. If the table already has pieces, delete them and run
  the backfill again. `start_pos` still counts from the start of `body`.
- The word search finds a number only as the text writes it: `8443/1992` does not
  find `8.443/1992`.
- A search with many common words takes longer, because PostgreSQL has to rank
  every piece that has one of them.

## Upgrading

From 0.5, with `all-minilm` and `bge-m3` as the installed models:

```sh
git pull
pip install -e .
pg-transformers load all-minilm bge-m3    # every installed model, in one command
```

This adds `pgt_chunks`. The models did not change, so stored embeddings stay
valid. `load` needs the files in `artifacts/`; if you deleted them, run the
build and the export from the [Quickstart](#quickstart) first. If `load` prints
a warning that the weights or the tokenizer changed, reconnect the sessions that
use the models and recompute the embeddings.

From 0.6, only `git pull` and `pip install -e .` are needed.

The Docker images include pgvector since 0.6.0, and 0.7.0 cut their download
from about 390 MB to 175 MB. To move the database from the repository to the
new image, make a backup and run this while the old container
still exists. Do not run `docker compose down` first: the new container would
start empty.

```sh
docker compose -f docker/compose.yml ps    # IMAGE ends with the tag you run now
export PGT_PLV8_TAG=<that tag>             # like 17-3.2.5
docker compose -f docker/compose.yml up -d --pull always --wait
```

Keep the tag: with another PostgreSQL version, the new container starts empty or
does not start.

Since 0.7.0 the images no longer contain Python and the files for compiling
other extensions, and the PostgreSQL 16 one has no `curl` and `wget`. If you
need them, install them in an image of your own, or stay on the old image by
adding `-0.6.2` to the tag.

If you had installed pgvector in the old container, also run
`alter extension vector update;` in each database that uses it, and read the
[notes on pgvector 1.0](https://github.com/pgvector/pgvector#upgrade-notes).

### From 0.4

As above, but build the kernels before `load`, because 0.5 made them faster:
`kernel/build.sh all-minilm bge-m3`. Afterwards reconnect the sessions that use
the models, because an open session keeps the old kernel. The weights did not
change, so `load` leaves them where they are, and you need no new export. One
exception: models exported by 0.4.0 may come from another HuggingFace revision
than the one that `models.toml` fixes since 0.4.1. `load` then asks you to
export the model again.

Without a warning from `load`, stored embeddings stay valid. The fp32 models
return the same embeddings up to float rounding (cosine 1.000000 with the old
ones, but not equal with `=`). The int8 models round a little differently: on the 86
reference texts, the new vector of a text has a cosine of at least 0.9977 with
the old one (0.999 without `bge-m3-int8`). That is less than what int8 already
differs from the original model, so you can search old vectors with new queries.

### From 0.3 or older

Export and load every installed model again, in one `load` command, then
reconnect your sessions. Models stored by older releases are refused until you
do. Some stored embeddings have to be recomputed: all of them unless you know
that the old kernels were good and the weights did not change, and then only
the ones whose token ids changed. [docs/upgrading.md](docs/upgrading.md) has the steps and the
queries that find them.

## How it works

- `kernel/` is a small Rust encoder forward pass (embeddings, multi-head
  attention, GELU FFN, LayerNorm, pooling, L2 normalize) compiled to
  wasm32+simd128, about 10-25KB. Model dims are compile-time constants that
  `build.rs` generates from `models.toml`; `quant = "int8"` entries compile
  the integer-GEMM kernel instead. Every model builds twice: a baseline
  SIMD blob that any plv8 3.1+ runs, and a relaxed-SIMD twin (FMA, int8
  dot products) that `pgt_load` picks automatically when the session's V8
  validates the feature (plv8 3.2.x / V8 11.4+).
- `sql/pg_transformers.sql` holds the loader and tokenizers. The loader
  copies weight chunks from tables into wasm memory one at a time; tokenizers
  (WordPiece and sentencepiece-unigram Viterbi) run in plv8 JavaScript with
  Unicode normalization shipped as precomputed data, since plv8's reduced ICU
  has no working `String.normalize`.
- `pg_transformers/` (Python) converts HF models to the weight layout, loads
  artifacts into a database, and verifies parity against ground truth.
- `tests/` re-checks all of it: exact tokenizer parity over the reference
  corpus, kernel numerics, end-to-end cosine, and the adversarial Unicode
  edge cases. `PGT_FULL_SWEEP=1` extends the tokenizer tests to every code
  point. [docs/ci.md](docs/ci.md) lists what runs on each push and weekly.

## Adding a model

Any post-LN BERT or XLM-RoBERTa sentence encoder ports with one registry
entry in `models.toml` and no code changes; the exporter validates the entry
against the real HF config. See [docs/adding-a-model.md](docs/adding-a-model.md).

## Deployment targets

The requirement is a capability, not a provider: plv8 whose V8 has
WebAssembly+SIMD, and enough memory for your model. `sql/probe.sql` checks
the first part in seconds. Verified so far: self-hosted PostgreSQL 17, AWS Aurora
PostgreSQL 18.3 and 17.9, AWS RDS PostgreSQL 17.10. The support matrix and
provider notes live in [docs/deployment](docs/deployment/README.md), and
matrix rows are community-contributed: run the probe on your provider and
open a PR.

## Acknowledgments

This project was designed, implemented and verified in collaboration with
Claude Fable 5 (Anthropic), working in Claude Code. Every model port is
machine-checked against its PyTorch original by the parity suite in tests/,
so correctness claims rest on the tests, not on who or what wrote the code.

## License

Apache-2.0 for everything in this repository. Converted model weights keep
the license of their source model (see the table above).
