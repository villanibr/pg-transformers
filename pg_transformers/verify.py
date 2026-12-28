"""Verify an in-DB model against the exported ground truth ({key}_refs.json).

Checks:
  1. tokenizer: pgt_tokenize must equal HF ids exactly, every ref
  2. numerics:  pgt_embed_ids on HF ids vs PyTorch embedding, only when 1
     found a difference. Otherwise 3 runs the same function on the same ids.
  3. end-to-end: pgt_embed(text) vs PyTorch embedding
  4. throughput: ms/doc on long refs, ms/query on short refs

2 and 3 check the cosine (dot product over both norms) and, separately, that
the vector has unit length: a plain dot product would mix the two up.

Needs only psycopg + numpy + artifacts. refs_emb subsamples the embed loops
for slow/big models (tokenizer parity always runs over ALL refs).
"""
import json
import os

import numpy as np
import psycopg

from . import registry

NORM_TOL = 1e-3  # same limit as pgt_embed_ids


def verify(key, dsn=None, refs_emb=0, thru_long=20, thru_short=40, flavor=None):
    art = registry.artifacts_dir()
    try:
        with open(os.path.join(art, f"{key}_refs.json"), encoding="utf-8") as f:
            refs = json.load(f)
    except FileNotFoundError as e:
        raise registry.UserError(f"{e.filename} not found; run pg-transformers export {key}") from e
    except ValueError as e:
        raise registry.UserError(f"{key}_refs.json is damaged ({e}); run pg-transformers "
                                 f"export {key} again") from e
    emb_refs = refs if refs_emb <= 0 else refs[:: max(1, len(refs) // refs_emb)][:refs_emb]
    thr = float(registry.model(key)["min_cosine"])

    conn = psycopg.connect(dsn or registry.default_dsn(), autocommit=True)
    cur = conn.cursor()
    cur.execute("select pgt_load(%s,%s)", (key, flavor))
    print(cur.fetchone()[0])
    ok = True

    # 1. tokenizer parity
    mism = 0
    for r in refs:
        cur.execute("select pgt_tokenize(%s,%s)", (key, r["text"]))
        if cur.fetchone()[0] != r["ids"]:
            mism += 1
    ok &= mism == 0
    print(f"tokenizer: {len(refs)-mism}/{len(refs)} exact id match")

    # 2. numeric parity (reference ids -> bypass tokenizer)
    if mism:
        ok &= _report("numerics", thr, *_compare(
            cur, key, "pgt_embed_ids", [(r["ids"], r["emb"]) for r in emb_refs]))

    # 3. end-to-end parity (text -> tokenizer -> embed)
    ok &= _report("end-to-end", thr, *_compare(
        cur, key, "pgt_embed", [(r["text"], r["emb"]) for r in emb_refs]))

    # 4. throughput, reported the way the community reports embedders:
    #    tokens/s on documents at a stated length, latency in ms for queries.
    #    Warm up first so the numbers are steady-state optimized code: V8
    #    tiers wasm up from its baseline compiler and cannot switch mid-call,
    #    so the first calls of a session run slower (see README).
    long_ids = [r["ids"] for r in refs if len(r["ids"]) > 120][:thru_long]
    short_ids = [r["ids"] for r in refs if 5 < len(r["ids"]) < 30][:thru_short]
    if long_ids:
        cur.execute("select pgt_bench_ids(%s,%s,1)", (key, json.dumps(long_ids[:2])))
        cur.fetchone()
        cur.execute("select pgt_bench_ids(%s,%s,1)", (key, json.dumps(long_ids)))
        ms = cur.fetchone()[0]
        ntok = sum(len(x) for x in long_ids)
        mtl = ntok / len(long_ids)
        print(f"throughput: {1000*ntok/ms:.0f} tokens/s on {len(long_ids)} docs "
              f"(mean {mtl:.0f} tok, {ms/len(long_ids):.0f} ms/doc)")
    if short_ids:
        cur.execute("select pgt_bench_ids(%s,%s,3)", (key, json.dumps(short_ids)))
        ms = cur.fetchone()[0]
        print(f"query latency: {ms/(3*len(short_ids)):.1f} ms "
              f"({len(short_ids)} queries of 5-30 tok, x3)")
    conn.close()
    print("verify: " + ("PASS" if ok else "FAIL"))
    return ok


def _compare(cur, key, fn, pairs):
    """(cosines with the truth, norms) of the vectors fn returns."""
    cs, norms = [], []
    for arg, truth in pairs:
        cur.execute(f"select {fn}(%s,%s)", (key, arg))
        cos, norm = cosine_and_norm(cur.fetchone()[0], truth)
        cs.append(cos)
        norms.append(norm)
    return np.array(cs), np.array(norms)


def cosine_and_norm(vec, truth):
    e, t = np.array(vec, dtype=np.float64), np.array(truth, dtype=np.float64)
    if e.shape != t.shape:
        raise ValueError(f"embedding has {e.size} dimensions, the reference has {t.size}")
    norm = float(np.linalg.norm(e))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(e @ t / (norm * np.linalg.norm(t))), norm


def _report(name, thr, cs, norms):
    """Print one line; True when every cosine and norm is good (NaN is not)."""
    off = np.abs(norms - 1)
    ok = bool((cs >= thr).all() and (off < NORM_TOL).all())
    print(f"{name}: mean_cos={cs.mean():.6f} worst_cos={cs.min():.6f} "
          f">={thr}: {100*(cs >= thr).mean():.1f}%, worst |norm-1|={off.max():.1e}"
          + ("" if ok else "  FAIL"))
    return ok
