"""Export a HuggingFace sentence-transformer to the kernel's weight layout.

Writes to artifacts/:
  {key}.wasm        built separately by kernel/build.sh
  {key}_word.bin    word-embedding table, f32 (int8 for quant variants)
  {key}_rest.bin    positions[:P] + type0 + emb_LN + per-layer weights, f32,
                    in the exact order kernel/src/lib.rs consumes them.
                    For quant="int8" the f32 part holds scales+biases+LN and
                    the int8 linear weights are appended after it (the QW
                    region); the loader splits by the kernel's byte counts.
  {key}_meta.json   dims + pooling + tokenizer flags, and the sha256 of the
                    other files here except the wasm; load checks them
  {key}_refs.json   reference texts with HF token ids + ground-truth embeddings
  {key}_wordpiece.json, or {key}_spm.json + {key}_nfkc.json
                    tokenizer data for the plv8 side (see tokenizer_data.py)

Registry dims are validated against the real HF config; mismatches fail loudly.
Every download of one export uses the same HF revision, which meta.json records
together with the version of the tokenizers library. The tokenizer data is
measured from that library, so its version is part of the result.
Needs the heavy deps: pip install -e '.[export]' in a clone.
"""
import hashlib
import json
import os

import numpy as np

from . import registry, tokenizer_data
from .load import FORMAT, artifact_files, vocab_kinds
from .reference_texts import build as build_texts


def _revision(m):
    """The commit to export: `revision` in models.toml, else the current main."""
    if m.get("revision"):
        return m["revision"]
    # A download and not a question to the API: it works offline too, with what
    # is in the cache. The path is .../snapshots/<commit>/config.json.
    from huggingface_hub import hf_hub_download
    return os.path.basename(os.path.dirname(hf_hub_download(m["hf_id"], "config.json")))


def export(key):
    import tokenizers
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    m = registry.model(key)
    out_dir = registry.artifacts_dir()
    hf_id, maxn, pos_off = m["hf_id"], m["max_tokens"], m["pos_offset"]
    revision = _revision(m)
    print(f"=== {key} ({hf_id} @ {revision[:12]}) ===", flush=True)

    st = SentenceTransformer(hf_id, device="cpu", revision=revision)
    if st.max_seq_length != maxn:
        print(f"  note: this port reads {maxn} tokens, the original {st.max_seq_length}; longer "
              "texts get other vectors than with sentence-transformers' default", flush=True)
    st.max_seq_length = maxn
    tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    encoder = st[0].auto_model
    cfg = encoder.config

    # The registry must match the real model. The self-test would refuse a wrong
    # value at load, but without saying which one it is.
    pad = encoder.embeddings.position_embeddings.padding_idx
    expect = {"vocab_size": cfg.vocab_size, "hidden": cfg.hidden_size,
              "layers": cfg.num_hidden_layers, "intermediate": cfg.intermediate_size,
              "heads": cfg.num_attention_heads, "pooling": st[1].pooling_mode,
              "pos_offset": 0 if pad is None else pad + 1,
              "ln_eps": float(cfg.layer_norm_eps)}
    for k, v in expect.items():
        if k not in m or (abs(m[k] - v) > 1e-15 if k == "ln_eps" else m[k] != v):
            raise registry.UserError(f"models.toml mismatch for {key}.{k}: registry {m.get(k)} != HF {v}")

    rows = encoder.embeddings.position_embeddings.num_embeddings
    if maxn + pos_off > rows:
        raise registry.UserError(f"models.toml: {key}.max_tokens is {maxn}, the model has "
                                 f"{rows - pos_off} positions")

    sd = {k: v.detach().numpy().astype(np.float32, copy=False) for k, v in encoder.state_dict().items()}
    V, H, L, I = cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size
    P = maxn + pos_off
    quant = m.get("quant") == "int8"
    print(f"  V={V} H={H} L={L} I={I} P={P} pool={m['pooling']}"
          + (" quant=int8" if quant else ""), flush=True)

    # meta.json is written last: while it is missing, nothing here is usable
    meta_path = os.path.join(out_dir, f"{key}_meta.json")
    if os.path.exists(meta_path):
        os.remove(meta_path)
    files = {}   # name -> sha256 of what we meant to write

    def write(name, *parts):
        digest = hashlib.sha256()
        with open(os.path.join(out_dir, f"{key}_{name}"), "wb") as f:
            for part in parts:
                f.write(part)
                digest.update(part)
        files[name] = digest.hexdigest()

    weights = layout(sd, m)
    for name, arrays in weights.items():
        write(name, *map(_bytes, arrays))
    word_bytes = V * H * (1 if quant else 4)
    qw_bytes = sum(a.nbytes for a in weights["rest.bin"] if a.dtype == np.int8)
    rest_bytes = sum(a.nbytes for a in weights["rest.bin"]) - qw_bytes
    print(f"  word {word_bytes/1e6:.0f}MB + rest {rest_bytes/1e6:.0f}MB"
          + (f" + qw {qw_bytes/1e6:.0f}MB" if quant else ""), flush=True)

    meta = {"format": FORMAT, "key": key, "hf_id": hf_id,
            "revision": revision, "tokenizers": tokenizers.__version__, "V": V, "H": H, "L": L, "I": I,
            "maxn": maxn, "pos_offset": pos_off, "pool_cls": m["pooling"] == "cls",
            "tokenizer": m["tokenizer"], "quant": m.get("quant"),
            "word_bytes": word_bytes, "rest_bytes": rest_bytes,
            "qw_bytes": qw_bytes, "files": files}
    if m.get("base") and _copy_base_artifacts(m["base"], meta, out_dir, write):
        print(f"  tokenizer/refs artifacts copied from base {m['base']}", flush=True)
    else:
        _export_vocab(key, m, tok, write)
        _export_refs(key, st, tok, maxn, write)
    assert sorted(files) == sorted(artifact_files(meta))
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print("  done", flush=True)


def layout(sd, m):
    """{file name: arrays} of a state dict, in the order in which the cursor in
    kernel/src/lib.rs reads them. m: the registry entry."""
    H, I, P = m["hidden"], m["intermediate"], m["max_tokens"] + m["pos_offset"]
    quant = m.get("quant") == "int8"
    f32, i8 = [], []

    def get(name, *shape):
        # a transposed matrix would have the right size and give wrong vectors
        if sd[name].shape != shape:
            raise ValueError(f"{name} has shape {sd[name].shape}, expected {shape}")
        return sd[name]

    def linear(name, dout, din):
        weight = get(name + ".weight", dout, din)
        if quant:
            weight, scale = _quant_rows(weight)
            f32.append(scale)
        (i8 if quant else f32).append(weight)
        f32.append(get(name + ".bias", dout))

    def norm(name):
        f32.extend((get(name + ".weight", H), get(name + ".bias", H)))

    name = "embeddings.position_embeddings.weight"
    f32.append(get(name, max(P, len(sd[name])), H)[:P])
    f32.append(sd["embeddings.token_type_embeddings.weight"][0])   # type 0 only
    norm("embeddings.LayerNorm")
    word = get("embeddings.word_embeddings.weight", m["vocab_size"], H)
    if quant:
        word, scale = _quant_rows(word)
        f32.append(scale)
    for n in range(m["layers"]):
        p = f"encoder.layer.{n}."
        for name in ("query", "key", "value"):
            linear(p + "attention.self." + name, H, H)
        linear(p + "attention.output.dense", H, H)
        norm(p + "attention.output.LayerNorm")
        linear(p + "intermediate.dense", I, H)
        linear(p + "output.dense", H, I)
        norm(p + "output.LayerNorm")
    return {"word.bin": [word], "rest.bin": f32 + i8}


def _bytes(a):
    """The array's memory, without a copy."""
    return np.ascontiguousarray(a).reshape(-1).view(np.uint8).data


def _quant_rows(a):
    """Symmetric per-row int8 quantization: q = round(w / scale), scale = amax/127."""
    amax = np.abs(a).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(a / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def _copy_base_artifacts(base, meta, out_dir, write):
    """Variant entries share the base model's tokenizer and reference outputs;
    reuse them if the base was exported from the same revision, with the same
    tokenizers library and data format, and the files are still what that
    export wrote. Returns False otherwise, so export makes them again."""
    names = ["refs.json"] + [f"{kind}.json" for kind in vocab_kinds(meta)]
    srcs = [os.path.join(out_dir, f"{base}_{n}") for n in names]
    base_meta = os.path.join(out_dir, f"{base}_meta.json")
    if not all(os.path.exists(s) for s in srcs + [base_meta]):
        return False
    with open(base_meta) as f:
        have = json.load(f)
    for k in ("format", "hf_id", "revision", "tokenizers", "tokenizer", "maxn", "pool_cls"):
        if have.get(k) != meta[k]:
            print(f"  not reusing {base}: its {k} is {have.get(k)}, this export has {meta[k]}",
                  flush=True)
            return False
    found = {}
    for n, s in zip(names, srcs):
        with open(s, "rb") as f:
            found[n] = f.read()
        if hashlib.sha256(found[n]).hexdigest() != have.get("files", {}).get(n):
            print(f"  not reusing {base}: {s} is not the file its export wrote", flush=True)
            return False
    for n, data in found.items():
        write(n, data)
    return True


def _export_vocab(key, m, tok, write):
    top = max(tok.get_vocab().values())
    if top >= m["vocab_size"]:
        raise registry.UserError(f"{key}: the tokenizer makes ids up to {top}, "
                         f"the model has {m['vocab_size']} embeddings")
    print("  measuring the tokenizer library over all code points (up to 1 min)...", flush=True)
    for kind, data in tokenizer_data.rows(tok, m["tokenizer"]).items():
        write(f"{kind}.json", tokenizer_data.dump(data).encode())
        print(f"  {kind}: {len(data.get('pieces') or data['map'])} entries", flush=True)


def _export_refs(key, st, tok, maxn, write):
    texts = build_texts()
    emb = st.encode(texts, batch_size=16, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False)
    refs = []
    for t, e in zip(texts, emb):
        ids = tok(t, truncation=True, max_length=maxn)["input_ids"]
        # the embedding must come from the ids we store beside it
        used = st.tokenizer(t, truncation=True, max_length=maxn)["input_ids"]
        if ids != used:
            raise registry.UserError(f"{key}: AutoTokenizer and SentenceTransformer disagree on {t[:60]!r}")
        refs.append({"text": t, "ids": ids, "emb": [round(float(x), 6) for x in e]})
    write("refs.json", json.dumps(refs, ensure_ascii=False).encode())
    print(f"  refs: {len(refs)}, emb dim {emb.shape[1]}", flush=True)
