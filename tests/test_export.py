"""Parts of the exporter that need no model and no network."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pg_transformers import export


def test_revision_comes_from_the_cache_when_offline(tmp_path):
    pytest.importorskip("huggingface_hub")
    commit = "0123456789abcdef0123456789abcdef01234567"
    repo = tmp_path / "hub" / "models--some--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit)
    (repo / "snapshots" / commit).mkdir(parents=True)
    (repo / "snapshots" / commit / "config.json").write_text("{}")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")}
    env |= {"HF_HOME": str(tmp_path), "HF_HUB_OFFLINE": "1", "PYTHONPATH": ROOT}
    code = "from pg_transformers.export import _revision; print(_revision({'hf_id': 'some/model'}))"
    r = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [commit]


def test_revision_in_the_registry_wins():
    assert export._revision({"hf_id": "some/model", "revision": "abc"}) == "abc"


def test_base_artifacts_are_reused_only_when_intact(tmp_path):
    names = ("refs.json", "wordpiece.json")
    for n in names:
        (tmp_path / f"base_{n}").write_text(n)
    meta = {"format": 2, "hf_id": "some/model", "revision": "abc", "tokenizers": "1", "tokenizer": "wordpiece",
            "maxn": 8, "pool_cls": False}
    files = {n: hashlib.sha256(n.encode()).hexdigest() for n in names}
    (tmp_path / "base_meta.json").write_text(json.dumps(meta | {"files": files}))
    written = {}
    copy = lambda m: export._copy_base_artifacts("base", m, str(tmp_path), written.__setitem__)
    assert copy(meta) and written == {n: n.encode() for n in names}
    written.clear()
    assert not copy(meta | {"revision": "other"})
    (tmp_path / "base_refs.json").write_text("refs.jsOn")   # same size
    assert not copy(meta) and not written
