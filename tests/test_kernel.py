"""Kernel tests outside PostgreSQL: the exports check, and the forward pass of a
tiny random XLM-R model against HuggingFace's own XLMRobertaModel.

The tiny model exists to test what the registered models rarely show: position
numbers when the text spells out "<pad>", and every number of tokens. It needs cargo with the wasm target,
node, torch and transformers, and is skipped where one is missing.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pg_transformers import registry, wasm_check
from pg_transformers.export import layout
from pg_transformers.verify import cosine_and_norm

# int8 kernels need H and I to be multiples of 128
# MAXN is no multiple of 4 or 8, the sizes in which the kernel takes tokens
V, H, L, I, HEADS, MAXN = 200, 128, 2, 256, 2, 35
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
MODELS = tomllib.loads(REGISTRY)

PAD = 1
SEQUENCES = [
    [0, 17, 45, 99, 2],                      # no pad: plain numbering
    [0, 17, PAD, 45, 99, 2],                 # in the middle
    [PAD, 0, 17, PAD, PAD, 45, 2, PAD],      # first, doubled, last
    [0] + [PAD, 33] * 16 + [45, 2],          # as long as the model takes
]
# every length, because the kernel has other code for the last 1 to 3 tokens
LENGTHS = [[0] + [3 + (7 * n + 31 * i) % (V - 3) for i in range(n - 1)] for n in range(1, MAXN + 1)]
LENGTHS += LENGTHS[4:7]   # short ones again: nothing may be left of the long ones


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
        _write_weights(sd, art, key)
    want = []
    with torch.no_grad():
        for ids in SEQUENCES + LENGTHS:
            # no padding: every token is real text, so the attention mask is all ones
            hidden = model(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)))
            pooled = hidden.last_hidden_state[0].mean(0)
            want.append((pooled / pooled.norm()).numpy())
    (art / "ids.json").write_text(json.dumps(SEQUENCES + LENGTHS))
    return art, want


def _write_weights(sd, art, key):
    for name, arrays in layout(sd, MODELS[key]).items():
        (art / f"{key}_{name}").write_bytes(b"".join(a.tobytes() for a in arrays))


@pytest.mark.parametrize("flavor", ["baseline", "relaxed"])
@pytest.mark.parametrize("key, limit", [("tiny", 0.99999), ("tiny-int8", 0.995)])
def test_embeddings_match_huggingface(tiny, key, limit, flavor):
    art, want = tiny
    out = []
    for tile in ("wide", "narrow"):
        r = subprocess.run(["node", os.path.join(ROOT, "bench", "node_wasm.js"), key,
                            "--flavor", flavor, "--tile", tile, "--artifacts", str(art),
                            "--embed", str(art / "ids.json")], text=True, capture_output=True)
        assert r.returncode == 0, r.stderr
        out.append(json.loads(r.stdout))
    assert out[0] == out[1]   # the tile is chosen by CPU and must not change any bit
    got = [cosine_and_norm(e, w) for e, w in zip(out[0], want, strict=True)]
    assert all(cos >= limit and abs(norm - 1) < 1e-3 for cos, norm in got), got


def synthetic(m):
    """A made-up state dict for a registry entry, the same on every machine."""
    out, h, i = {}, m["hidden"], m["intermediate"]

    def put(name, *shape):
        n = int(np.prod(shape))
        values = (np.arange(n, dtype=np.int64) * 7919 + 104729 * len(out)) % 2003 - 1001
        out[name] = (values.astype(np.float32) / 1024).reshape(shape)

    def pair(name, *shape):
        put(name + ".weight", *shape)
        put(name + ".bias", shape[0])

    put("embeddings.word_embeddings.weight", m["vocab_size"], h)
    put("embeddings.position_embeddings.weight", m["max_tokens"] + m["pos_offset"] + 3, h)
    put("embeddings.token_type_embeddings.weight", 2, h)
    pair("embeddings.LayerNorm", h)
    for n in range(m["layers"]):
        p = f"encoder.layer.{n}."
        for name in ("attention.self.query", "attention.self.key", "attention.self.value",
                     "attention.output.dense"):
            pair(p + name, h, h)
        pair(p + "attention.output.LayerNorm", h)
        pair(p + "intermediate.dense", i, h)
        pair(p + "output.dense", h, i)
        pair(p + "output.LayerNorm", h)
    return out


# made with the exporter of 0.4.1. A kernel and an exporter that change together
# pass the test above, but the kernel no longer reads the weights already stored
# in databases. If these must change, raise FORMAT in load.py.
FORMAT_2 = {
    "tiny": ("3db47fd2a97f6224dfa274a803be7e06c4083a2a5d4b49393155d2686a1e540d",
             "b4eaf82b4a3bba26eea0050febc2cb1c4c6f728da944310285c7d93726190374"),
    "tiny-int8": ("c1292e0ca851866d5bb94c2c3fb37e05d57054b37c5170e3eb9d0f290cccc8f8",
                  "02e2f333f55d1dd0361ff0696102ef545e853ab36bdcd1295d764436154ffb50"),
}


@pytest.mark.parametrize("key", MODELS)
def test_the_weight_files_keep_their_format(key):
    files = layout(synthetic(MODELS[key]), MODELS[key])
    assert list(files) == ["word.bin", "rest.bin"]
    assert tuple(hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()
                 for arrays in files.values()) == FORMAT_2[key]


def test_layout_refuses_a_transposed_matrix():
    m = MODELS["tiny"]
    sd = synthetic(m)
    for name in ("encoder.layer.1.intermediate.dense.weight", "encoder.layer.1.output.dense.weight"):
        with pytest.raises(ValueError, match=name):
            layout(sd | {name: sd[name].T}, m)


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
                    '[c]\nbase = "a"\nmin_cosine = 0.99\n[d]\n')
    monkeypatch.setattr(registry, "registry_path", lambda: str(path))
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
