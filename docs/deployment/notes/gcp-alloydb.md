# GCP AlloyDB for PostgreSQL

Probe-verified on AlloyDB PostgreSQL 18.3 (plv8 3.2.3), us-east4, 8 vCPU
primary instance (2026-08).

- `CREATE EXTENSION plv8` works with a role in `alloydbsuperuser`. plv8 3.2.3
  is on AlloyDB's [supported-extension
  list](https://docs.cloud.google.com/alloydb/docs/reference/extensions);
  PL/Rust, plpython and plperl are not, so wasm-in-plv8 is again the only
  route to a compute kernel here.
- Full probe pass, including **relaxed SIMD** (FMA + int8 dot kernels) on
  x86_64. plv8 3.2.3 carries a V8 new enough for it, same as the Aurora 18
  row.
- **No `plv8.memory_limit` GUC exists** on AlloyDB (`SHOW` errors with
  "unrecognized configuration parameter"), unlike AWS builds which pin it to
  256 MB. The probe could reserve the full 2560 MB it tries, so no limit
  stops `bge-m3` fp32. Whether it fits depends on the free RAM of the instance.
- bytea arrives in plv8 as `Uint8Array`, and `globalThis` persists across
  calls within a session, so per-session weight caching behaves as designed.
- AlloyDB's own AI surface does not replace this. `ml_predict_row()` and
  `google_ml.predict_row()` always call a **remote** endpoint over the
  network, and the proxy models that do run locally are scoped to AlloyDB's
  built-in `ai.if` / `ai.rank` functions, not to user-supplied models. If you
  want a model to run in the database process, plv8 is the way.
- Pairs naturally with `vector` (0.8.2.google-1) and `alloydb_scann`, both
  preinstalled, so `pgt_embed` output drops straight into a ScaNN index.
- Private IP only by default: reach the instance over a peered network or a
  subnet router before the probe can connect.
