"""In-DB parity for every exported+loaded model.

Prereqs: kernel/build.sh, `pg-transformers export <key>`, `pg-transformers
load <key>`, and a reachable database ($PGT_DSN). Models without artifacts
are skipped, so CI can run with just all-minilm.

  PGT_MODELS=all-minilm pytest tests/test_parity.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pg_transformers import registry
from pg_transformers.verify import verify

KEYS = os.environ.get("PGT_MODELS", "").split(",") if os.environ.get("PGT_MODELS") \
    else list(registry.load_registry())


# auto picks the relaxed-simd kernel when the session's V8 supports it and
# the baseline one otherwise; 'baseline' forces the kernel every V8 can run,
# so both code paths stay covered on a modern plv8
@pytest.mark.parametrize("flavor", [None, "baseline"], ids=["auto", "baseline"])
@pytest.mark.parametrize("key", KEYS)
def test_parity(key, flavor):
    refs = os.path.join(registry.artifacts_dir(), f"{key}_refs.json")
    if not os.path.exists(refs):
        # asked for by name: a skip would look like a pass
        (pytest.fail if os.environ.get("PGT_MODELS") else pytest.skip)(
            f"no artifacts for {key}; run export+load first")
    refs_emb = int(os.environ.get("PGT_REFS_EMB", "0"))
    assert verify(key, refs_emb=refs_emb, flavor=flavor), f"{key} failed parity"
