# Continuous integration

## On every push to main and every pull request

`.github/workflows/ci.yml` uses fixed versions: Rust from
`rust-toolchain.toml` and Python packages from `.github/constraints.txt`. It
builds the kernels of every registered model, exports four of them, and runs
the test suite inside these databases:

| plv8 | PostgreSQL | CPU | fp32 kernel | int8 kernel |
|---|---|---|---|---|
| 3.2.5 (V8 11.5) | 17 | x86 | relaxed SIMD | baseline |
| 3.2.5 (V8 11.5) | 18 | x86 | relaxed SIMD | baseline |
| 3.2.5 (V8 11.5) | 19 | x86 | relaxed SIMD | baseline |
| 3.1.10 (V8 9.7) | 16 | x86 | baseline | baseline |
| 3.2.5 (V8 11.5) | 17 | Arm | relaxed SIMD | relaxed SIMD |
| 3.2.5 (V8 11.5) | 18 | Arm | relaxed SIMD | relaxed SIMD |
| 3.2.5 (V8 11.5) | 19 | Arm | relaxed SIMD | relaxed SIMD |
| 3.1.10 (V8 9.7) | 16 | Arm | baseline | baseline |

`.github/scripts/check_database.py` fails the run when the PostgreSQL version,
the plv8 version or the kernel that `pgt_load` picks is not the one in this table.
The parity tests run each model with that kernel and then with the baseline
one, unless they are the same.

It also fails when the database has no pgvector, which the test of the README's
SQL (`tests/test_readme.py`) needs.

`build-image` runs only on demand. It builds the images under temporary tags,
runs all of the above on them, and moves the public tags only if everything
passed. A push or a pull request is tested with the public images, so after a
change to `docker/`, run it on the branch before you merge:
`gh workflow run build-image.yml --ref <branch>`.

The four models are `all-minilm` (uncased WordPiece, fp32), `all-minilm-int8`,
`serafim-100m-int8` (cased WordPiece) and `multilingual-minilm-int8`
(sentencepiece). The tokenizers of `bge-m3` and `multilingual-e5-small` are
tested too, without their weights. CI does not run the other registered
models; run `pytest tests/` locally after exporting and loading them.

The database images are public:
`ghcr.io/villanibr/postgres-plv8`, with the tags `17-3.2.5`, `18-3.2.5`,
`19-3.2.5` and `16-3.1.10`, all built by the `build-image` workflow from
`docker/Dockerfile`. They are the official `postgres` images plus plv8, pgvector and
`ca-certificates`, without compilers. To compile another extension in an image
based on them, install `postgresql-server-dev-$PG_MAJOR` first.

plv8 3.1.10 no longer builds, so `16-3.1.10` takes its files from an image that
already has them, kept as `16-3.1.10-base`. Never delete that tag. Use
`16-3.1.10` for tests, not for a server: PostgreSQL 16.16
[asks](https://www.postgresql.org/docs/16/release-16-16.html) to rebuild
extensions for full protection against CVE-2026-6460.

To go back to an earlier image, point the public tag at an earlier run. Each
run keeps its images as `<tag>-<run id>`, and the
input `keep-as` of `build-image` keeps the public images of that moment as
`<tag>-<keep-as>`. The last images with the build tools are `<tag>-0.6.2`. The
last ones without pgvector are `17-3.2.5-0.5.0`, `18-3.2.5-0.5.0`,
`19-3.2.5-0.5.0` and `16-3.1.10-base`:

```sh
image=ghcr.io/villanibr/postgres-plv8
docker buildx imagetools create -t "${image}:17-3.2.5" -t "${image}:17" -t "${image}:latest" \
  "${image}:17-3.2.5-<run id>"
```

Use a run that passed. `17` and `latest` follow `17-3.2.5`, `18` follows
`18-3.2.5`, and `19` follows `19-3.2.5`. If the last job of `build-image` stops
halfway, only some of the tags have moved: run that job again.

## Every week

`.github/workflows/weekly.yml` runs the same jobs with the newest stable Rust,
and again with beta, both with the newest Python packages that
`pyproject.toml` allows. The stable run also sets `PGT_FULL_SWEEP=1`, which
compares the tokenizers with HuggingFace on every code point. When a run
fails, the workflow opens an issue named "Weekly CI failed", or adds a comment
if one is already open. Close the issue once it is fixed.

GitHub [disables scheduled workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
in a public repository after 60 days without repository activity. The weekly
run then stops, and no issue tells you. Nothing here works around that. Each
push to `main` checks the state of the workflow and shows a warning on the run
when it is off. To turn it on again:

```sh
gh workflow enable weekly.yml
gh workflow run weekly.yml      # optional: run it now
```

## Updating the pins

- Rust: change `channel` in `rust-toolchain.toml`, then run `cargo update` in
  `kernel/`.
- Python: run the command at the top of `.github/constraints.txt`.
- plv8: change `docker/Dockerfile`, the versions in `build-image.yml` and the
  tag in `docker/compose.yml` and `ci.yml`, then run `build-image` on the branch.
- pgvector: change `PGVECTOR_VERSION` in `docker/Dockerfile` and the version in
  the README, then run `build-image` on the branch.
