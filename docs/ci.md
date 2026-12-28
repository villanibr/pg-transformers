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
| 3.2.5 (V8 11.5) | 19 | Arm | relaxed SIMD | relaxed SIMD |

`.github/scripts/check_database.py` fails the run when the PostgreSQL version,
the plv8 version or the kernel that `pgt_load` picks is not the one in this table.
The parity tests run each model with that kernel and then with the baseline
one, unless they are the same.

`build-image` cancels a query in each new image before it moves the public tag.
A pull request that changes `docker/` is tested with the images already
published: run `build-image` on its branch first.

The four models are `all-minilm` (uncased WordPiece, fp32), `all-minilm-int8`,
`serafim-100m-int8` (cased WordPiece) and `multilingual-minilm-int8`
(sentencepiece). The tokenizers of `bge-m3` and `multilingual-e5-small` are
tested too, without their weights. CI does not run the other registered
models; run `pytest tests/` locally after exporting and loading them.

The database images are public:
`ghcr.io/villanibr/postgres-plv8`, with the tags `17-3.2.5`, `18-3.2.5`,
`19-3.2.5` and `16-3.1.10`. The `build-image` workflow builds the first three
from `docker/Dockerfile`. The last can only be copied, because plv8 3.1.10 no longer builds.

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
- plv8: change `docker/Dockerfile` and the tag in `build-image.yml`, run that
  workflow, then change the tag in `docker/compose.yml` and in `ci.yml`.
