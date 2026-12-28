"""Kernel tests outside PostgreSQL: the exports check, and the forward pass of a
tiny random XLM-R model against HuggingFace's own XLMRobertaModel.

The tiny model exists to test what the registered models rarely show: position
numbers when the text spells out "<pad>". It needs cargo with the wasm target,
node, torch and transformers, and is skipped where one is missing.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pg_transformers import registry, wasm_check
from pg_transformers.verify import cosine_and_norm

# int8 kernels need H and I to be multiples of 128
V, H, L, I, HEADS, MAXN = 200, 128, 2, 256, 2, 32
REGISTRY = "\n".join(f"""
[{key}]
vocab_size = {V}
hidden = {H}
layers = {L}
intermediate = {I}
heads = {HEADS}
max_tokens = {MAXN}
pos_offset = 2
ln_eps = 1e-5
pooling = "mean"
quant = "{quant}"
""" for key, quant in (("tiny", ""), ("tiny-int8", "int8")))

PAD = 1
SEQUENCES = [
    [0, 17, 45, 99, 2],                      # no pad: plain numbering
    [0, 17, PAD, 45, 99, 2],                 # in the middle
    [PAD, 0, 17, PAD, PAD, 45, 2, PAD],      # first, doubled, last
    [0] + [PAD, 33] * 15 + [2],              # as long as the model takes
]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    for tool in ("cargo", "node"):
        if not shutil.which(tool):
            pytest.skip(f"{tool} not found")
    root = tmp_path_factory.mktemp("tiny")
    shutil.copytree(os.path.join(ROOT, "kernel"), root / "kernel",
                    ignore=shutil.ignore_patterns("target"))
    # without the pin cargo uses the default toolchain, which may be another
    # version and may lack the wasm target
    shutil.copy(os.path.join(ROOT, "rust-toolchain.toml"), root)
    rustc = [subprocess.check_output(["rustc", "--version"], cwd=d) for d in (ROOT, root)]
    assert rustc[0] == rustc[1]
    (root / "pg_transformers").mkdir()
    shutil.copy(os.path.join(ROOT, "pg_transformers", "wasm_check.py"), root / "pg_transformers")
    (root / "models.toml").write_text(REGISTRY)
    art = root / "artifacts"
    env = {k: v for k, v in os.environ.items() if k != "PGT_ARTIFACTS"}
    env["CARGO_TARGET_DIR"] = str(root / "elsewhere")   # build.sh must not follow it
    r = subprocess.run(["sh", "kernel/build.sh"], cwd=root, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert r.returncode == 0, r.stdout[-3000:]

    torch.manual_seed(7)
    model = transformers.XLMRobertaModel(transformers.XLMRobertaConfig(
        vocab_size=V, hidden_size=H, num_hidden_layers=L, num_attention_heads=HEADS,
        intermediate_size=I, max_position_embeddings=MAXN + 2, type_vocab_size=1,
        layer_norm_eps=1e-5, pad_token_id=PAD, bos_token_id=0, eos_token_id=2,
        initializer_range=0.2), add_pooling_layer=False).eval()
    sd = {k: v.numpy().astype(np.float32) for k, v in model.state_dict().items()}
    for key in ("tiny", "tiny-int8"):
        _write_weights(sd, art, key, quant=key.endswith("int8"))
    want = []
    with torch.no_grad():
        for ids in SEQUENCES:
            # no padding: every token is real text, so the attention mask is all ones
            hidden = model(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)))
            pooled = hidden.last_hidden_state[0].mean(0)
            want.append((pooled / pooled.norm()).numpy())
    (art / "ids.json").write_text(json.dumps(SEQUENCES))
    return art, want


def _write_weights(sd, art, key, quant):
    """Same layout as pg_transformers/export.py, from a state dict."""
    f32, i8 = [], []

    def quantize(a):
        scale = (np.abs(a).max(axis=1) / 127).astype(np.float32)
        return np.rint(a / scale[:, None]).astype(np.int8), scale

    def linear(name):
        w = sd[name + ".weight"]
        if quant:
            q, scale = quantize(w)
            i8.append(q)
            f32.append(scale)
        else:
            f32.append(w)
        f32.append(sd[name + ".bias"])

    def norm(name):
        f32.extend((sd[name + ".weight"], sd[name + ".bias"]))

    word = sd["embeddings.word_embeddings.weight"]
    f32.append(sd["embeddings.position_embeddings.weight"][:MAXN + 2])
    f32.append(sd["embeddings.token_type_embeddings.weight"][0])
    norm("embeddings.LayerNorm")
    if quant:
        word, scale = quantize(np.where(np.abs(word).max(axis=1, keepdims=True) > 0, word, 1e-9))
        f32.append(scale)
    for layer in range(L):
        p = f"encoder.layer.{layer}."
        for name in ("query", "key", "value"):
            linear(p + "attention.self." + name)
        linear(p + "attention.output.dense")
        norm(p + "attention.output.LayerNorm")
        linear(p + "intermediate.dense")
        linear(p + "output.dense")
        norm(p + "output.LayerNorm")
    (art / f"{key}_word.bin").write_bytes(word.tobytes())
    (art / f"{key}_rest.bin").write_bytes(b"".join(a.tobytes() for a in f32 + i8))


@pytest.mark.parametrize("flavor", ["baseline", "relaxed"])
@pytest.mark.parametrize("key, limit", [("tiny", 0.99999), ("tiny-int8", 0.995)])
def test_pad_token_positions(tiny, key, limit, flavor):
    art, want = tiny
    r = subprocess.run(["node", os.path.join(ROOT, "bench", "node_wasm.js"), key,
                        "--flavor", flavor, "--artifacts", str(art),
                        "--embed", str(art / "ids.json")], text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    got = [cosine_and_norm(e, w) for e, w in zip(json.loads(r.stdout), want, strict=True)]
    assert all(cos >= limit and abs(norm - 1) < 1e-3 for cos, norm in got), got


def test_built_kernels_have_the_exports(tiny):
    art, _ = tiny
    for name in ("tiny.wasm", "tiny.relaxed.wasm", "tiny-int8.wasm", "tiny-int8.relaxed.wasm"):
        assert wasm_check.missing((art / name).read_bytes()) == []
    # the same bytes twice: build.sh installed something other than its last build
    for key in ("tiny", "tiny-int8"):
        assert (art / f"{key}.wasm").read_bytes() != (art / f"{key}.relaxed.wasm").read_bytes()


def test_min_cosine_is_not_inherited(tmp_path, monkeypatch):
    path = tmp_path / "models.toml"
    path.write_text('[a]\nmin_cosine = 0.9999\n[b]\nbase = "a"\nquant = "int8"\n'
                    '[c]\nbase = "a"\nmin_cosine = 0.99\n[d]\nhidden = 1\n')
    monkeypatch.setenv("PGT_REGISTRY", str(path))
    assert {k: m["min_cosine"] for k, m in registry.load_registry().items()} == {
        "a": 0.9999, "b": 0.995, "c": 0.99, "d": 0.99999}


# --- wasm_check -------------------------------------------------------------

def _wasm(names):
    """A wasm binary that only has an export section."""
    body = bytes([len(names)])
    for name, kind in names.items():
        body += bytes([len(name)]) + name.encode() + bytes([kind, 0])
    size = len(body)
    return b"\0asm\1\0\0\0" + bytes([7, size & 0x7F | 0x80, size >> 7]) + body


def test_wasm_check(tmp_path):
    good = {n: 0 for n in wasm_check.FUNCTIONS} | {"memory": 2}
    assert wasm_check.missing(_wasm(good)) == []
    assert wasm_check.missing(_wasm({k: v for k, v in good.items() if k != "forward"})) == ["forward"]
    assert wasm_check.missing(_wasm(good | {"memory": 0})) == ["memory"]
    assert wasm_check.missing(_wasm(good | {"forward": 3})) == ["forward"]
    ok, bad, cut = tmp_path / "ok.wasm", tmp_path / "bad.wasm", tmp_path / "cut.wasm"
    ok.write_bytes(_wasm(good))
    bad.write_bytes(_wasm({"memory": 2}))
    cut.write_bytes(_wasm(good)[:40])
    assert wasm_check.main([str(ok)]) == 0
    assert wasm_check.main([str(ok), str(bad)]) == 1
    assert wasm_check.main([str(cut)]) == 1
    assert wasm_check.main([str(tmp_path / "none.wasm")]) == 1


def test_cosine_does_not_hide_a_wrong_length():
    cos, norm = cosine_and_norm([3.0, 4.0], [0.6, 0.8])
    assert cos == pytest.approx(1) and norm == pytest.approx(5)
    cos, norm = cosine_and_norm([float("nan"), 1.0], [0.6, 0.8])
    assert not cos >= 0 and not norm >= 0
