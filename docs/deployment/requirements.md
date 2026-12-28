# Requirements (the capability contract)

pg-transformers does not target providers; it targets capabilities. If your
PostgreSQL has these, it runs, whoever hosts it:

1. **plv8 >= 3.1** installed (`CREATE EXTENSION plv8`). On managed offerings
   this means plv8 is on the provider's extension allow-list; no native code
   of ours is ever installed.
   On PostgreSQL 19, plv8 3.2.5 as released has a serious bug on Arm
   ([plv8 issue 622](https://github.com/plv8/plv8/issues/622)): once a session
   has called any plv8 function, a `statement_timeout` crashes the whole
   server, and a manual cancel (Ctrl+C, `pg_cancel_backend`) sometimes does.
   PostgreSQL 19 passes more arguments to its signal handlers, and plv8 puts
   them back in a way that loses them. On x86 our tests did not crash, but the
   handler still reads invalid data. Our `19-3.2.5` image has a fix,
   [docker/plv8-pg19-signals.patch](../../docker/plv8-pg19-signals.patch).
   With another build of plv8, apply it or stay on PostgreSQL 18.
2. **WebAssembly with SIMD** exposed by plv8's V8. True for every plv8 3.1+
   build we have seen, but verify with the probe.
   Relaxed SIMD (FMA and int8 dot-product instructions) is optional and
   picked up automatically when present: plv8 3.2.x bundles V8 11.5, which
   has it; plv8 3.1.x bundles V8 9.7, which does not. On AWS that maps to
   PostgreSQL 18 (plv8 3.2.4) vs PostgreSQL 14-17 (plv8 3.1.10). What it
   buys depends on the CPU: on Arm (Graviton, Apple) the int8 variants are
   2-3x as fast with it and fp32 about 1.4x; on x86 only the fp32
   models gain (5-13%, FMA). `pgt_load` never auto-picks relaxed for int8
   models on x86: plv8's V8 (11.5) has no VNNI lowering for the relaxed
   int8 dot (it ties the baseline kernel at best), and its first-tier
   compiler miscompiles the instruction (crbug.com/1484978, fixed only in
   V8 11.9), giving wrong embeddings until tier-up - measured on Sapphire
   Rapids. Do not force `--flavor relaxed` for int8 models on x86.
3. **Memory** for the model you pick, per session that embeds (measured
   backend RSS: weights + tokenizer data + activations):
   - all-minilm: ~0.24GB (int8 variant ~0.11GB)
   - serafim-100m: ~0.60GB (int8 ~0.29GB)
   - multilingual-minilm: ~0.72GB (int8 ~0.37GB)
   - multilingual-e5-small: ~0.74GB (int8 ~0.38GB)
   - serafim-335m: ~1.5GB (int8 ~0.56GB)
   - bge-m3: ~2.4GB (int8 ~0.79GB)
4. **Long-lived sessions.** Weights load once per connection (sub-second for
   small models, a few seconds for bge-m3), followed by a short self-test,
   and are cached in `globalThis`.
   Use a connection pooler (pgbouncer, RDS Proxy) so the cache is reused; see
   [Running in production](../production.md). The cache is per model key: if one database has two
   installations in different schemas with different models under the same key,
   do not use both in one session.

Run `sql/probe.sql` (or `pg-transformers probe --dsn ...`) to check all of
this in one shot, except the memory. It prints PASS/FAIL per capability, and
how much address space a model can reserve. That is not free RAM: a server with
1 GB can also reserve 2.5 GB, and it kills the session, which restarts
PostgreSQL for everybody, once a model fills more than there is. Compare the
server's free memory with the list above.

Notes that apply everywhere:

- The first embed of a session runs 20-30% slower than steady state: V8
  compiles wasm with its baseline compiler first, tiers hot functions up to
  the optimizing compiler in the background, and cannot switch in the middle
  of a call. `SET plv8.v8_flags = '--no-liftoff'` (a session-settable GUC,
  set it before the first plv8 call, e.g. in a pooler connect hook) compiles
  optimized code upfront and removes the penalty; steady state is unchanged.
- The wasm memory lives outside V8's heap accounting; a `plv8.memory_limit`
  GUC (where it exists) does not block it, and the GUC is session-settable
  anyway.
- bytea may arrive in JS as `Uint8Array` or `ArrayBuffer` depending on the
  plv8 build; the loader accepts both.
- `load` replaces a model in one transaction. When the weights changed, that
  needs disk space for the old and the new ones until it commits. Identical
  weights stay in place and need no extra space.
- Storage: weights are stored once in `pgt_word`/`pgt_rest` (TOAST-ed bytea
  chunks); size on disk is roughly the f32 weight bytes.
