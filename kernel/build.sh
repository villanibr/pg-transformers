#!/bin/sh
# Build the wasm32+simd128 kernel for models -> ../artifacts/<key>.wasm,
# plus a +relaxed-simd twin -> <key>.relaxed.wasm (FMA on the fp32 path,
# SDOT/VNNI int8 dot products on int8 models; needs V8 11.4+, e.g. plv8
# 3.2.x). pgt_load() picks the right one at run time.
# Usage: ./build.sh [key ...]     (default: every model in ../models.toml)
# PGT_ARTIFACTS changes the output directory, as it does for the Python tools.
set -e
OUT="${PGT_ARTIFACTS:-$(dirname "$0")/../artifacts}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
cd "$(dirname "$0")"
KEYS="${*:-$(python3 -c "import tomllib; print(' '.join(tomllib.load(open('../models.toml','rb'))))")}"
# --target-dir below: CARGO_TARGET_DIR would put the kernel elsewhere, and this
# script would install the one an earlier build left here
BUILT=target/wasm32-unknown-unknown/release/pgt_kernel.wasm
# Check the exports before copying, so a kernel the loader cannot use never
# replaces a good one.
install_wasm() {
  python3 ../pg_transformers/wasm_check.py "$BUILT"
  cp "$BUILT" "$1"
}
for k in $KEYS; do
  PGT_MODEL="$k" RUSTFLAGS="-C target-feature=+simd128" \
    cargo build --release --target wasm32-unknown-unknown --target-dir target
  install_wasm "$OUT/$k.wasm"
  PGT_MODEL="$k" RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" \
    cargo build --release --target wasm32-unknown-unknown --target-dir target
  install_wasm "$OUT/$k.relaxed.wasm"
  echo "built $OUT/$k.wasm ($(wc -c < "$OUT/$k.wasm") bytes)" \
       "+ $k.relaxed.wasm ($(wc -c < "$OUT/$k.relaxed.wasm") bytes)"
done
