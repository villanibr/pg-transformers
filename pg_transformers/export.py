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
Needs the heavy deps: pip install 'pg-transformers[export]'.
"""
import hashlib
import json
import os

import numpy as np

from . import registry, tokenizer_data
from .load import artifact_files, vocab_kinds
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

    # the registry must match the real model; a silent mismatch would produce
    # garbage embeddings with no error, so fail here instead
    expect = {"vocab_size": cfg.vocab_size, "hidden": cfg.hidden_size,
              "layers": cfg.num_hidden_layers, "intermediate": cfg.intermediate_size,
              "heads": cfg.num_attention_heads,
              "ln_eps": float(cfg.layer_norm_eps)}
    for k, v in expect.items():
        if (abs(m[k] - v) > 1e-15 if k == "ln_eps" else m[k] != v):
            raise SystemExit(f"models.toml mismatch for {key}.{k}: registry {m[k]} != HF {v}")

    sd = {k: v.detach().numpy().astype(np.float32) for k, v in encoder.state_dict().items()}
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

    word = sd["embeddings.word_embeddings.weight"]
    if quant:
        qword, wscale = _quant_rows(word)
        write("word.bin", _bytes(qword))
    else:
        write("word.bin", _bytes(word))

    parts, qparts = [], []
    def add(name, shape):
        a = sd[name]
        assert a.shape == shape, (name, a.shape, shape)
        parts.append(a.ravel())
    def addq(wname, bname, shape):
        # int8 linear: scale + bias go to the f32 part, weights to the QW part
        a = sd[wname]
        assert a.shape == shape, (wname, a.shape, shape)
        q, s = _quant_rows(a)
        qparts.append(q.ravel())
        parts.append(s)
        add(bname, (shape[0],))
    pos = sd["embeddings.position_embeddings.weight"]
    assert pos.shape[0] >= P and pos.shape[1] == H, ("position_embeddings", pos.shape)
    parts.append(pos[:P].ravel())
    parts.append(sd["embeddings.token_type_embeddings.weight"][0].ravel())  # type 0 only
    add("embeddings.LayerNorm.weight", (H,))
    add("embeddings.LayerNorm.bias", (H,))
    if quant:
        parts.append(wscale)
    for l in range(L):
        p = f"encoder.layer.{l}."
        if quant:
            addq(p + "attention.self.query.weight", p + "attention.self.query.bias", (H, H))
            addq(p + "attention.self.key.weight", p + "attention.self.key.bias", (H, H))
            addq(p + "attention.self.value.weight", p + "attention.self.value.bias", (H, H))
            addq(p + "attention.output.dense.weight", p + "attention.output.dense.bias", (H, H))
            add(p + "attention.output.LayerNorm.weight", (H,)); add(p + "attention.output.LayerNorm.bias", (H,))
            addq(p + "intermediate.dense.weight", p + "intermediate.dense.bias", (I, H))
            addq(p + "output.dense.weight", p + "output.dense.bias", (H, I))
            add(p + "output.LayerNorm.weight", (H,)); add(p + "output.LayerNorm.bias", (H,))
        else:
            add(p + "attention.self.query.weight", (H, H)); add(p + "attention.self.query.bias", (H,))
            add(p + "attention.self.key.weight", (H, H));   add(p + "attention.self.key.bias", (H,))
            add(p + "attention.self.value.weight", (H, H)); add(p + "attention.self.value.bias", (H,))
            add(p + "attention.output.dense.weight", (H, H)); add(p + "attention.output.dense.bias", (H,))
            add(p + "attention.output.LayerNorm.weight", (H,)); add(p + "attention.output.LayerNorm.bias", (H,))
            add(p + "intermediate.dense.weight", (I, H)); add(p + "intermediate.dense.bias", (I,))
            add(p + "output.dense.weight", (H, I)); add(p + "output.dense.bias", (H,))
            add(p + "output.LayerNorm.weight", (H,)); add(p + "output.LayerNorm.bias", (H,))
    rest = np.concatenate(parts).astype(np.float32)
    qw = np.concatenate(qparts) if qparts else np.zeros(0, dtype=np.int8)
    write("rest.bin", _bytes(rest), _bytes(qw))
    word_bytes = V * H * (1 if quant else 4)
    print(f"  word {word_bytes/1e6:.0f}MB + rest {rest.size*4/1e6:.0f}MB"
          + (f" + qw {qw.size/1e6:.0f}MB" if quant else ""), flush=True)

    meta = {"format": tokenizer_data.FORMAT, "key": key, "hf_id": hf_id,
            "revision": revision, "tokenizers": tokenizers.__version__, "V": V, "H": H, "L": L, "I": I,
            "maxn": maxn, "pos_offset": pos_off, "pool_cls": m["pooling"] == "cls",
            "tokenizer": m["tokenizer"], "quant": m.get("quant"),
            "word_bytes": word_bytes, "rest_bytes": int(rest.size) * 4,
            "qw_bytes": int(qw.size), "files": files}
    if m.get("base") and _copy_base_artifacts(m["base"], meta, out_dir, write):
        print(f"  tokenizer/refs artifacts copied from base {m['base']}", flush=True)
    else:
        _export_vocab(key, m, tok, write)
        _export_refs(key, st, tok, maxn, write)
    assert sorted(files) == sorted(artifact_files(meta))
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print("  done", flush=True)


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
        raise SystemExit(f"{key}: the tokenizer makes ids up to {top}, "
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
            raise SystemExit(f"{key}: AutoTokenizer and SentenceTransformer disagree on {t[:60]!r}")
        refs.append({"text": t, "ids": ids, "emb": [round(float(x), 6) for x in e]})
    write("refs.json", json.dumps(refs, ensure_ascii=False).encode())
    print(f"  refs: {len(refs)}, emb dim {emb.shape[1]}", flush=True)
