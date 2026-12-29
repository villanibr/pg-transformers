# Self-hosted PostgreSQL

Verified with all six models on PostgreSQL 17 + plv8 3.2.4 (arm64 and
x86_64 containers).

- `docker compose -f docker/compose.yml up -d --wait` starts PostgreSQL 17 + plv8
  3.2.5 + pgvector 1.0.0 on port 5432, pulling the prebuilt multi-arch image from
  `ghcr.io/villanibr/postgres-plv8` (amd64 + arm64). To compile
  plv8 from source instead, add the override: `docker compose -f
  docker/compose.yml -f docker/compose.build.yml up -d --build`, without
  `PGT_PLV8_TAG`: it always builds PostgreSQL 17. The
  `16-3.1.10` tag of the same image reproduces the plv8 3.1.x (V8 9.7)
  environment of AWS RDS/Aurora on PostgreSQL 14-17; start it with
  `PGT_PLV8_TAG=16-3.1.10 docker compose -f docker/compose.yml up -d --wait`.
  That tag is for tests, because its plv8 gets no security fixes. It can only be
  pulled: plv8 3.1.10 no longer builds from source,
  because V8 removed the tag it checks out.
- For an existing server, install plv8 3.1+ from your distro packages or from
  source (https://github.com/plv8/plv8), then run `sql/probe.sql`.
- Memory: the per-session model weights live in the backend process, not
  shared buffers. Size `work_mem`-style thinking accordingly: N sessions
  embedding with bge-m3 = N x 2.4GB of RSS (0.79GB for bge-m3-int8) on top
  of normal PostgreSQL usage.
