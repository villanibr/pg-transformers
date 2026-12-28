# Adding a model

Any post-LN BERT or XLM-RoBERTa sentence encoder (the sentence-transformers
kind: token embeddings, N encoder layers, mean or CLS pooling, L2 normalize)
ports without code changes.

## Requirements

- Architecture: BERT or XLM-R shaped, post-LayerNorm, GELU FFN. RoPE models,
  pre-LN models, and decoder LLMs need kernel changes.
- Dims: `hidden`, `intermediate` and `hidden/heads` must be multiples of 16
  (the SIMD dot product's unroll). For int8, `hidden` and `intermediate` must
  be multiples of 128. Checked at build time.
- Tokenizer: WordPiece (cased or uncased) or sentencepiece unigram. A new
  tokenizer family needs a new plv8 function. The exporter stops when the
  tokenizer has a setting that the SQL functions do not implement.

## Steps

1. Add an entry to `models.toml`. Copy the dims from the model's
   `config.json` on HuggingFace (`vocab_size`, `hidden_size` -> `hidden`,
   `num_hidden_layers` -> `layers`, `intermediate_size` -> `intermediate`,
   `num_attention_heads` -> `heads`, `layer_norm_eps` -> `ln_eps`).
   `pos_offset` is 0 for BERT, 2 for RoBERTa-family. `max_tokens` is the
   sentence-transformers `max_seq_length`; the exporter prints a note when they
   differ. It checks the values copied from `config.json` and stops on a
   mismatch. A wrong `pos_offset` or `pooling` shows up only later, when `load`
   refuses the model.
   Set `revision` to the HuggingFace commit you tested. Without it the exporter
   takes the newest one (offline, the one in the HuggingFace cache) and records
   it in the meta.

2. Build and convert:

   ```sh
   kernel/build.sh my-model
   pg-transformers export my-model     # downloads from HF, writes artifacts/
   ```

3. Load and verify:

   ```sh
   pg-transformers load my-model --dsn ...
   pg-transformers verify my-model --dsn ...
   pytest tests/ -k my-model
   ```

   `verify` must show exact tokenizer match and end-to-end cosine ~1.0
   against the PyTorch ground truth. If the tokenizer diverges, `pytest
   tests/test_edge_cases.py` prints the texts and the ids that differ. Run it
   once with `PGT_FULL_SWEEP=1` to cover every code point.

4. Open a PR with the registry entry and the verify output. Do not commit
   weights; artifacts stay local (bring-your-own-weights).

## int8 variants

Any model gets a weight-only int8 variant with a two-line registry entry:

```toml
[my-model-int8]
base = "my-model"       # inherits every field except min_cosine
quant = "int8"
```

Linear weights and the word table are stored as int8 with one f32 scale per
output row; biases, LayerNorm and positions stay f32. Weights shrink 4x. At
run time the kernel quantizes each linear's input activations per token and
per column block, and computes the GEMM in the integer domain. The baseline
SIMD build uses exact u8 activations (128-column blocks) and
`i32x4.dot_i16x8_s`; the relaxed-SIMD build quantizes to u7 (64-column
blocks), which is the relaxed int8 dot's deterministic envelope, so each
16 columns cost a single SDOT on Arm. On x86 `pgt_load` keeps int8 models
on the baseline kernel, which V8 lowers better there. This makes the int8
variants the fastest ones. The port is no longer bit-exact, so `verify`
checks cosine against the fp32 PyTorch ground truth with a limit of 0.995
instead of the 0.99999 for exact ports (`min_cosine` in the entry overrides it); state the measured worst-case
cosine in your PR. Export reuses the base model's tokenizer and reference
artifacts when they are present. The kernel mechanics behind all of this
are in [kernel-notes.md](kernel-notes.md).

## Sizing

Per-session memory is roughly the f32 weight bytes plus activations and
tokenizer data: `4 * (vocab_size * hidden + layers * (12 * hidden^2 + ...))`.
Measured RSS reference points: 22M params = ~0.24GB, 100M = ~0.60GB,
118M with a 250k vocab = ~0.73GB, 335M = ~1.5GB, 568M = ~2.4GB; int8
variants ~0.11/0.29/0.37/0.56/0.79GB. Check the target's free
memory before porting something big; `sql/probe.sql` cannot tell.
