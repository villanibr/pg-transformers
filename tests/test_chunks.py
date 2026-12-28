"""Tests for pgt_chunks: contract properties, break choices, errors, runtime and search.

Runs against every tokenizer selected by PGT_MODELS / PGT_TOKENIZER_ONLY (same
variables as test_edge_cases.py), plus own-database checks reusing test_runtime.py.
"""
import base64
import itertools
import os
import random
import sys
import time
import unicodedata

import psycopg
import pytest
from psycopg import conninfo
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from pg_transformers import reference_texts, registry
from pg_transformers.load import load
from pg_transformers.verify import cosine_and_norm
from test_edge_cases import (
    KEYS,
    ONLY,
    SENTENCES,
    TEXTS,
    Model,
    each_model,
    emoji_texts,
    long_texts,
    mark_texts,
    model,
    random_texts,
    special_texts,
)
from test_runtime import (
    KEY as RUNTIME_KEY,
    META as RUNTIME_META,
    _admin,
    _dsn,
    _new_db,
    db,
    empty_db,
    install_old,
    loaded_template,
    one,
    session,
)

# Exact JavaScript \s plus U+0085 (NEL).
WS = frozenset(
    "\t\n\x0b\x0c\r \x85\xa0\u2028\u2029\ufeff"
    + "".join(chr(c) for c in range(0x110000) if unicodedata.category(chr(c)) == "Zs")
)

WEIGHTED = [k for k in KEYS if k not in ONLY]
each_weighted = pytest.mark.parametrize("model", WEIGHTED, indirect=True, scope="module")
needs_runtime = pytest.mark.skipif(not os.path.exists(RUNTIME_META), reason=f"no artifacts for {RUNTIME_KEY}")

# seconds for 1 MB; a laptop needs 1 to 9, and CI machines are slower
TIME_LIMIT = 90

_NO_TRUNC_CACHE = {}


def trim_ws(text):
    a, b = 0, len(text)
    while a < b and text[a] in WS:
        a += 1
    while b > a and text[b - 1] in WS:
        b -= 1
    return text[a:b]


def no_trunc_tokenizer(m):
    """Clone of m.fast with truncation and padding off, leaving m.fast untouched."""
    tok = _NO_TRUNC_CACHE.get(m.key)
    if tok is None:
        tok = Tokenizer.from_str(m.fast.to_str())
        tok.no_truncation()
        tok.no_padding()
        _NO_TRUNC_CACHE[m.key] = tok
    return tok


def hf_lengths(m, texts):
    if not texts:
        return []
    return [len(e.ids) for e in no_trunc_tokenizer(m).encode_batch_fast(texts)]


def chunks_batch(m, texts, max_tokens=None, overlap=None, prefix="", use_defaults=False, check_substr=True):
    """Run pgt_chunks over a batch of texts in one SQL round-trip."""
    substr_expr = "substr(u.t, c.start_pos, length(c.chunk)) = c.chunk" if check_substr else "true"
    if use_defaults:
        m.cur.execute(
            f"select u.o, c.idx, c.start_pos, c.tokens, c.chunk, {substr_expr} "
            "from unnest(%s::text[]) with ordinality u(t, o) "
            "cross join lateral pgt_chunks(%s, u.t) c "
            "order by u.o, c.idx",
            (texts, m.key),
        )
    else:
        m.cur.execute(
            f"select u.o, c.idx, c.start_pos, c.tokens, c.chunk, {substr_expr} "
            "from unnest(%s::text[]) with ordinality u(t, o) "
            "cross join lateral pgt_chunks(%s, u.t, %s, %s, %s) c "
            "order by u.o, c.idx",
            (texts, m.key, max_tokens, overlap, prefix),
        )
    grouped = [[] for _ in texts]
    for o, idx, start_pos, tokens, chunk, substr_ok in m.cur.fetchall():
        grouped[o - 1].append((idx, start_pos, tokens, chunk, substr_ok))
    return grouped


def check_properties(m, texts, max_tokens=None, overlap=None, prefix="",
                     use_defaults=False, require_prose_overlap=False, batch=400,
                     grouped_override=None):
    """Check every contract property of pgt_chunks across a sequence of texts."""
    limit = m.maxn if max_tokens is None else max_tokens
    pfx = "" if prefix is None else prefix
    special, pfx_tokens = hf_lengths(m, ["", pfx])
    assert special == 2, f"{m.key}: expected 2 special tokens, got {special}"
    room = limit - pfx_tokens
    eff_overlap = room // 10 if overlap is None else overlap

    it = iter(texts)
    total = 0
    while part := list(itertools.islice(it, batch)):
        total += len(part)
        if grouped_override is not None:
            grouped = grouped_override
            grouped_override = None
        else:
            grouped = chunks_batch(m, part, max_tokens, overlap, prefix, use_defaults=use_defaults)

        # Collect strings for batched un-truncated HF tokenization.
        trimmed_list = []
        trimmed_idx = {}
        chunk_inputs = []
        shared_inputs = []

        for ti, (text, rows) in enumerate(zip(part, grouped, strict=True)):
            if text is None:
                continue
            tr = trim_ws(text)
            if not tr:
                continue
            trimmed_idx[ti] = len(trimmed_list)
            trimmed_list.append(pfx + tr)
            prev_end = None
            for _, start_pos, _, chunk, _ in rows:
                chunk_inputs.append(pfx + chunk)
                s = start_pos - 1
                if prev_end is not None and s < prev_end:
                    shared_inputs.append(text[s:prev_end])
                prev_end = s + len(chunk)

        trimmed_lens = hf_lengths(m, trimmed_list)
        chunk_lens = iter(hf_lengths(m, chunk_inputs))
        shared_lens = iter(hf_lengths(m, shared_inputs))

        for ti, (text, rows) in enumerate(zip(part, grouped, strict=True)):
            tag = f"{m.key} (max_tokens={max_tokens}, overlap={overlap}, prefix={pfx!r}, text={ascii((text or '')[:80])})"
            if text is None or not trim_ws(text):
                assert rows == [], f"blank/NULL produced rows: {tag}"
                continue

            tr = trim_ws(text)
            assert rows, f"non-blank text produced no rows: {tag}"

            prev_s = prev_e = None
            shared_any = False
            for want_idx, (idx, start_pos, tokens, chunk, substr_ok) in enumerate(rows, 1):
                hf_n = next(chunk_lens)
                assert idx == want_idx, f"idx {idx} != {want_idx}: {tag}"
                assert substr_ok is True, f"SQL substr mismatch at idx {idx}: {tag}"
                assert chunk, f"empty chunk at idx {idx}: {tag}"
                assert tokens == hf_n, f"tokens {tokens} != HF {hf_n} at idx {idx}: {tag}"
                assert tokens <= limit, f"tokens {tokens} > limit {limit} at idx {idx}: {tag}"

                s = start_pos - 1
                e = s + len(chunk)
                assert 0 <= s < e <= len(text), f"bad bounds [{s}, {e}) for len {len(text)}: {tag}"
                assert text[s:e] == chunk, f"Python slice mismatch at idx {idx}: {tag}"

                if prev_s is None:
                    gap = text[:s]
                    assert all(ch in WS for ch in gap), f"uncovered prefix char {ascii(gap[:40])}: {tag}"
                else:
                    assert s > prev_s, f"start did not increase ({prev_s} -> {s}): {tag}"
                    assert e > prev_e, f"end did not increase ({prev_e} -> {e}): {tag}"
                    if s > prev_e:
                        gap = text[prev_e:s]
                        assert all(ch in WS for ch in gap), f"uncovered gap {ascii(gap[:40])}: {tag}"
                    elif s < prev_e:
                        assert eff_overlap > 0, f"overlap=0 shared [{s}, {prev_e}): {tag}"
                        shared_n = next(shared_lens) - special
                        assert shared_n <= eff_overlap, (
                            f"shared content tokens {shared_n} > overlap {eff_overlap}: {tag}"
                        )
                        if shared_n > 0:
                            shared_any = True
                prev_s, prev_e = s, e

            tail = text[prev_e:]
            assert all(ch in WS for ch in tail), f"uncovered suffix char {ascii(tail[:40])}: {tag}"

            whole_n = trimmed_lens[trimmed_idx[ti]]
            if whole_n <= limit:
                assert len(rows) == 1 and rows[0][3] == tr, (
                    f"fitting text ({whole_n} <= {limit}) gave {len(rows)} rows: {tag}"
                )
            else:
                assert len(rows) >= 2, f"overflowing text ({whole_n} > {limit}) gave 1 row: {tag}"
                if require_prose_overlap:
                    assert shared_any, f"default overlap shared nothing in multi-chunk prose: {tag}"
    assert total > 0


# ----------------------------------------------------------------- 1. properties

def _property_corpus(m):
    rng = random.Random(42)
    b64 = base64.b64encode(bytes(range(256)) * 12).decode("ascii")
    blanks = [
        None, "", "   ", "\t\n\r\x0b\x0c", "\u0085", "\u2028\u2029\u3000\u00a0\ufeff",
        " \u0085 \ufeff\u3000\t\n ",
    ]
    no_spaces = [
        "合同无效请确认台湾民法典条款" * 80,
        "สัญญาเป็นโมฆะน้ำใจที่กรุงเทพฯกฎหมายแพ่ง" * 80,
        b64,
        "x" * 1500,
        "é" * 800,
        "中" * 800,
    ]
    marks = [
        "e\u0301" * 400,
        "a" + "\u0301" * 250 + "b" + "\u0301" * 250,
        unicodedata.normalize("NFD", " ".join(SENTENCES * 4)),
        "a\u302e\U0001d165" * 250,
        "\u0301" * 400,
        " ".join(mark_texts(rng, 120)),
    ]
    emojis = [
        "👨\u200d👩\u200d👧\u200d👦" * 200,
        "👍🏽" * 250,
        "🇧🇷🇵🇹🏴󠁧󠁢󠁥󠁮󠁧󠁿" * 120,
        "1️⃣#️⃣" * 200,
        "ok 👍🏽 ❤️ 👨\u200d👩\u200d👧 🇧🇷 " * 150,
        " ".join(emoji_texts(rng, 120)),
    ]
    specials = special_texts(m.tok) + [
        " ".join(special_texts(m.tok)),
        "".join(m.tok.all_special_tokens) * 80,
        " ".join(m.tok.all_special_tokens * 60),
    ]
    zw = [
        "\u200b",
        "\u200b " * 400,
        "\u200b" * 500,
        "word\u200b" * 300,
        "\u200b " * 40 + " ".join(SENTENCES * 2) + " \u200b" * 40,
        "\u200c\u200d\u2060" * 300,
        "a\u200b\u200c\u200d\u2060b " * 200,
        " \u0085hello\u0085world\u0085 ",
    ]
    rand_short = random_texts(rng, 120, m.tok)
    rand_long = [" ".join(random_texts(rng, 15, m.tok)) for _ in range(25)]
    return (
        blanks
        + list(TEXTS)
        + reference_texts.build()
        + long_texts(m.maxn)
        + no_spaces
        + marks
        + emojis
        + specials
        + zw
        + rand_short
        + rand_long
    )


@each_model
def test_oracle_sees_overflow_and_keeps_model_hf(model):
    """The un-truncated oracle must report lengths above maxn without breaking Model.hf."""
    control = " ".join(reference_texts.SENTENCES * 6)
    untruncated = hf_lengths(model, [control])[0]
    assert untruncated > model.maxn, f"{model.key}: control text ({untruncated}) did not exceed {model.maxn}"
    # Model.hf must still truncate to model.maxn.
    ids = model.hf([control])[0].strip("{}").split(",")
    assert len(ids) == model.maxn


@each_model
def test_properties_default_and_params(model):
    corpus = _property_corpus(model)
    # Full corpus with default arguments (SQL defaults).
    check_properties(model, corpus, use_defaults=True)

    # Focused subset (covers every category) across parameter combinations.
    rng = random.Random(99)
    sample = (
        [None, "", "  \u0085\ufeff  ", "\u200b", "palavra", " ".join(SENTENCES * 4)]
        + [
            "合同无效请确认台湾民法典条款" * 40,
            "สัญญาเป็นโมฆะน้ำใจที่กรุงเทพฯกฎหมายแพ่ง" * 40,
            base64.b64encode(bytes(range(256)) * 6).decode("ascii"),
            "e\u0301" * 200,
            "👨\u200d👩\u200d👧\u200d👦" * 100,
            " ".join(model.tok.all_special_tokens * 40),
            "\u200b " * 200 + "end",
            " ".join(random_texts(rng, 20, model.tok)),
        ]
        + reference_texts.build()[-6:]
    )
    check_properties(model, sample, max_tokens=None, overlap=0, prefix="")
    check_properties(model, sample, max_tokens=None, overlap=None, prefix=None)
    check_properties(model, sample, max_tokens=34, overlap=0, prefix="")
    check_properties(model, sample, max_tokens=34, overlap=16, prefix="")
    check_properties(model, sample, max_tokens=64, overlap=None, prefix="passage: ")
    check_properties(model, sample, max_tokens=64, overlap=10, prefix="query: ")
    check_properties(model, sample, max_tokens=None, overlap=None, prefix="Representação: ")

    # Default overlap must share content tokens in multi-chunk prose.
    prose = [
        "\n\n".join(" ".join(reference_texts.SENTENCES[i:i + 5]) for i in range(0, len(reference_texts.SENTENCES), 5))
        + "\n\n" + " ".join(reference_texts.SENTENCES * 3),
        " ".join(SENTENCES * 6),
    ]
    check_properties(model, prose, max_tokens=64, overlap=None, prefix="", require_prose_overlap=True)
    check_properties(model, prose, use_defaults=True, require_prose_overlap=True)


# --------------------------------------------------------------- 2. break choice

# The texts are sized for this vocabulary, where each of their words is one token
BREAK_KEY = next((k for k in KEYS if k.removesuffix("-int8") == "all-minilm"), None)
on_all_minilm = pytest.mark.parametrize(
    "model",
    [BREAK_KEY or pytest.param("none", marks=pytest.mark.skip(reason="all-minilm is not among the tested models"))],
    indirect=True,
    scope="module",
)


@on_all_minilm
def test_break_choice_paragraph_and_sentence(model):
    # Paragraph end preferred over a later sentence end and word boundary.
    para1 = "alpha " * 38 + "paragraph ended."
    para2 = "beta " * 8 + "later sentence. " + "gamma " * 45
    text = para1 + "\n\n" + para2
    rows = chunks_batch(model, [text], max_tokens=64, overlap=0)[0]
    assert len(rows) >= 2
    assert rows[0][3] == para1

    # Also with CRLF paragraph break and form feed.
    for sep in ("\r\n\r\n", "\f", "\u2029"):
        rows = chunks_batch(model, [para1 + sep + para2], max_tokens=64, overlap=0)[0]
        assert rows[0][3] == para1

    # Sentence end preferred over a later single line break.
    sent1 = "alpha " * 36 + "sentence finished."
    after = "Beta " + "beta " * 9 + "line\n" + "gamma " * 45
    rows = chunks_batch(model, [sent1 + " " + after], max_tokens=64, overlap=0)[0]
    assert len(rows) >= 2
    assert rows[0][3] == sent1


@on_all_minilm
@pytest.mark.parametrize("snippet, forbidden_end", [
    ("Dr. Silva stated that ", "Dr."),
    ("Pursuant to art. 5 of the code ", "art."),
    ("Acme Holdings S.A. announced that ", "S.A."),
    ("\n5.1. General provisions apply ", "5.1."),
], ids=["Dr.", "art.-5", "S.A.", "5.1.-line-start"])
def test_break_choice_abbreviations_and_line_numbers(model, snippet, forbidden_end):
    # Earlier real sentence end (~38 tokens), then the non-sentence dot (~46-50 tokens),
    # then overflow text: the cut must stay at the real sentence end, never after the dot.
    first = "alpha " * 35 + "real end."
    rest = "Beta " + "beta " * 5 + snippet + "gamma " * 45
    text = first + " " + rest
    rows = chunks_batch(model, [text], max_tokens=64, overlap=0)[0]
    assert len(rows) >= 2
    assert rows[0][3] == first
    assert not rows[0][3].endswith(forbidden_end)

    # Without an earlier sentence end, a later line break is preferred over the dot.
    before_line = "alpha " * 36 + snippet + "continues here"
    text2 = before_line + "\n" + "gamma " * 45
    rows2 = chunks_batch(model, [text2], max_tokens=64, overlap=0)[0]
    assert len(rows2) >= 2
    assert rows2[0][3] == before_line
    assert not rows2[0][3].endswith(forbidden_end)


@on_all_minilm
@pytest.mark.parametrize("label", ["10.", "5.1.", "Art. 10.", "Section 5.", "CLÁUSULA 5.", "## 5.", "XII.", "§ 2."])
def test_clause_label_stays_with_its_clause(model, label):
    """Clauses on lines of their own: the cut goes before the label, not after it."""
    before = "The rent is due." + " It is paid." * 6
    text = before + "\n" + label + " The tenant" + " must pay" * 20 + "."
    rows = chunks_batch(model, [text], max_tokens=48, overlap=0)[0]
    assert rows[0][3] == before
    assert rows[1][3].startswith(label)


@on_all_minilm
def test_closing_mark_after_a_space_stays_with_its_sentence(model):
    first = "a " * 25 + "non. »"
    rows = chunks_batch(model, [first + " Elle " + "b " * 60], max_tokens=48, overlap=0)[0]
    assert rows[0][3] == first


@on_all_minilm
def test_break_choice_words_of_prose_never_cut(model):
    # Pure prose sentences (Portuguese, English, French) without URLs or long docket numbers.
    prose_sentences = reference_texts.SENTENCES[:25]
    prose = "\n\n".join(
        " ".join(prose_sentences[(i * 4) % len(prose_sentences):][:4])
        for i in range(20)
    )
    for max_tokens, overlap in ((40, 0), (64, None), (64, 10), (128, 0), (None, None)):
        rows = chunks_batch(model, [prose], max_tokens=max_tokens, overlap=overlap)[0]
        assert len(rows) >= 2
        for idx, start_pos, _, chunk, substr_ok in rows:
            assert substr_ok is True
            s = start_pos - 1
            e = s + len(chunk)
            assert s == 0 or prose[s - 1] in WS, f"cut inside word at start of chunk {idx}: {prose[max(0, s-10):s+10]!r}"
            assert e == len(prose) or prose[e] in WS, f"cut inside word at end of chunk {idx}: {prose[e-10:e+10]!r}"


# ------------------------------------------------------------ 3. design review

@each_model
def test_design_review_inputs(model):
    # 1. prefix 'abc', max_tokens 35, 'abc ' + 'a '*31 + '\u200b '*10000
    zw_text = "abc " + "a " * 31 + "\u200b " * 10000
    abc_n = hf_lengths(model, ["abc"])[0]
    if 35 - abc_n >= 32:
        t0 = time.monotonic()
        check_properties(model, [zw_text], max_tokens=35, overlap=None, prefix="abc")
        assert time.monotonic() - t0 < TIME_LIMIT
    else:
        with pytest.raises(psycopg.Error, match="less than 32"):
            chunks_batch(model, [zw_text], max_tokens=35, overlap=None, prefix="abc")
        t0 = time.monotonic()
        check_properties(model, [zw_text], max_tokens=32 + abc_n, overlap=None, prefix="abc")
        assert time.monotonic() - t0 < TIME_LIMIT

    # 2. prefix 'x', max_tokens 35, overlap 16, 'a '*16 + 'international ' + 'a '*15 + 'xqzv'*4
    ov_text = "a " * 16 + "international " + "a " * 15 + "xqzv" * 4
    x_n = hf_lengths(model, ["x"])[0]
    if 35 - x_n >= 32:
        check_properties(model, [ov_text], max_tokens=35, overlap=16, prefix="x")
    else:
        with pytest.raises(psycopg.Error, match="less than 32"):
            chunks_batch(model, [ov_text], max_tokens=35, overlap=16, prefix="x")
        check_properties(model, [ov_text], max_tokens=32 + x_n, overlap=16, prefix="x")

    # 3. '中'*349525 (~1 MB of CJK without spaces)
    cjk_1mb = "中" * 349525
    t0 = time.monotonic()
    grouped = chunks_batch(model, [cjk_1mb], use_defaults=True, check_substr=False)
    elapsed = time.monotonic() - t0
    assert elapsed < TIME_LIMIT, f"{model.key}: '中'*349525 took {elapsed:.2f}s"
    assert grouped[0]
    check_properties(model, [cjk_1mb], use_defaults=True, grouped_override=grouped)
    for row in (grouped[0][0], grouped[0][len(grouped[0]) // 2], grouped[0][-1]):
        assert model.cur.execute(
            "select substr(%s, %s, length(%s)) = %s", (cjk_1mb, row[1], row[3], row[3])
        ).fetchone()[0]

    # Closing marks in a row, which once took quadratic time: 43 s for these
    t0 = time.monotonic()
    chunks_batch(model, [") " * 320_000], use_defaults=True, check_substr=False)
    assert time.monotonic() - t0 < TIME_LIMIT / 3

    # 4. 1 MB prose text in reasonable time (time pgt_chunks itself; PostgreSQL substr() on
    # a 1 MB TOASTed UTF-8 value is O(N) per chunk and dominates for +chars models)
    unit = " ".join(reference_texts.SENTENCES) + "\n\n"
    prose_1mb = unit * (1_048_576 // len(unit.encode("utf-8")) + 2)
    while len(prose_1mb.encode("utf-8")) > 1_048_576:
        prose_1mb = prose_1mb[:-256]
    prose_1mb += " end."
    assert len(prose_1mb.encode("utf-8")) >= 1_048_000
    t0 = time.monotonic()
    grouped = chunks_batch(model, [prose_1mb], use_defaults=True, check_substr=False)
    elapsed = time.monotonic() - t0
    assert elapsed < TIME_LIMIT, f"{model.key}: 1 MB prose took {elapsed:.2f}s"
    assert grouped[0]
    check_properties(model, [prose_1mb], use_defaults=True, grouped_override=grouped)
    for row in (grouped[0][0], grouped[0][len(grouped[0]) // 2], grouped[0][-1]):
        assert model.cur.execute(
            "select substr(%s, %s, length(%s)) = %s", (prose_1mb, row[1], row[3], row[3])
        ).fetchone()[0]


DESIGN_SPECIFIC = [k for k in KEYS if k.removesuffix("-int8") in ("all-minilm", "multilingual-minilm")]


@pytest.mark.parametrize("model", DESIGN_SPECIFIC, indirect=True, scope="module")
def test_design_review_model_specific(model):
    base = model.key.removesuffix("-int8")
    if base == "multilingual-minilm":
        for text in ("合同。" * 50, "中" * 125):
            rows = chunks_batch(model, [text], use_defaults=True)[0]
            assert len(rows) == 1 and rows[0][3] == text
            check_properties(model, [text], use_defaults=True)
    else:
        p1 = "a " * 123 + "done."
        p2 = "A " + "a " * 127 + "done."
        text = p1 + "\n\n" + p2
        rows = chunks_batch(model, [text], use_defaults=True)[0]
        assert len(rows) == 2 and rows[0][3] == p1
        check_properties(model, [text], use_defaults=True)
        rows0 = chunks_batch(model, [text], max_tokens=None, overlap=0, prefix="")[0]
        assert [r[3] for r in rows0] == [p1, p2]


# ------------------------------------------------------------------- 4. errors

@each_model
def test_errors(model):
    sample = "hello world " * 20
    half_default = (model.maxn - 2) // 2
    bad_cases = [
        (model.maxn + 1, None, "", "takes at most"),
        (33, None, "", "less than 32"),
        (1, None, "", "less than 32"),
        (0, None, "", "less than 32"),
        (-1, None, "", "less than 32"),
        (-100, None, "", "less than 32"),
        (None, -1, "", "overlap must be between"),
        (None, half_default + 1, "", "overlap must be between"),
        (64, 32, "", "overlap must be between"),
        (40, None, "word " * 10, "after the prefix"),
        (40, None, "word " * 60, "after the prefix"),
        (None, None, "a" * 10001, "longer than 10000"),
        (None, None, " " * 10001, "longer than 10000"),
    ]
    for max_tokens, overlap, prefix, match in bad_cases:
        with pytest.raises(psycopg.Error, match=match):
            model.cur.execute(
                "select * from pgt_chunks(%s, %s, %s, %s, %s)",
                (model.key, sample, max_tokens, overlap, prefix),
            )

    # Exact boundaries succeed and errors do not spoil the session.
    for max_tokens, overlap in ((34, 0), (34, 16), (64, 31), (model.maxn, half_default)):
        rows = chunks_batch(model, [sample], max_tokens=max_tokens, overlap=overlap, prefix="")[0]
        assert rows


# ------------------------------------------------------------- 5. own database

@needs_runtime
def test_autoload_in_fresh_session(db):
    text = " ".join(reference_texts.SENTENCES * 4)
    with session(db) as c:
        rows = c.execute(
            "select idx, start_pos, tokens, chunk, substr(%s, start_pos, length(chunk)) = chunk "
            "from pgt_chunks(%s, %s, 64, 0)",
            (text, RUNTIME_KEY, text),
        ).fetchall()
        assert one(c, "select pgt_load(%s)", RUNTIME_KEY).startswith("already loaded")
    assert len(rows) >= 2
    assert all(r[4] for r in rows)


@needs_runtime
@pytest.mark.parametrize("path", ["''", "pg_catalog", "pg_temp, public"])
def test_works_from_another_search_path(db, path):
    text = " ".join(reference_texts.SENTENCES * 4)
    with session(db) as c:
        for table in ("pgt_model", "pgt_rest", "pgt_word", "pgt_vocab"):
            c.execute(f"create temp table {table} (like public.{table})")
        c.execute(f"set search_path = {path}")
        rows = c.execute(
            "select idx, start_pos, tokens, chunk, pg_catalog.substr(%s, start_pos, pg_catalog.length(chunk)) = chunk "
            "from public.pgt_chunks(%s, %s, 64, 0)",
            (text, RUNTIME_KEY, text),
        ).fetchall()
    assert len(rows) >= 2
    assert all(r[4] for r in rows)


@needs_runtime
def test_public_does_not_get_pgt_chunks_without_pgt_tokenize(empty_db, db):
    # Upgrade from 0.3.3 where PUBLIC has no pgt_tokenize (even while other
    # functions stay granted): PUBLIC must not get the new pgt_chunks.
    install_old(empty_db)
    with session(empty_db) as c:
        c.execute("create function pgt_chunks(j jsonb) returns jsonb language sql as 'select j'")   # not ours
        c.execute("revoke execute on function pgt_tokenize(text, text) from public")
    load(RUNTIME_KEY, dsn=empty_db)
    with session(empty_db) as c:
        assert not one(c, "select has_function_privilege('public', 'pgt_chunks(text,text,int,int,text)', 'execute')")

    # Control: a fresh install where PUBLIC has pgt_tokenize also gives PUBLIC pgt_chunks.
    with session(db) as c:
        assert one(c, "select has_function_privilege('public', 'pgt_chunks(text,text,int,int,text)', 'execute')")


@needs_runtime
def test_sql_ascii_database_positions():
    name = _new_db(options="encoding 'SQL_ASCII' locale 'C'")
    try:
        dsn = conninfo.make_conninfo(_dsn(name), client_encoding="UTF8")
        load(RUNTIME_KEY, dsn=dsn)
        text = (
            "Ação café — €100 中文 😀 🇧🇷 𝓒 "
            + " ".join(reference_texts.SENTENCES[:12])
            + " fim 😀 中文 café."
        )
        raw = text.encode("utf-8")
        with session(dsn) as c:
            for overlap in (0, 6):
                rows = c.execute(
                    "select idx, start_pos, tokens, chunk, substr(%s, start_pos, length(chunk)) = chunk "
                    "from pgt_chunks(%s, %s, 40, %s)",
                    (text, RUNTIME_KEY, text, overlap),
                ).fetchall()
                assert len(rows) >= 3
                saw_byte_offset_gt_char = False
                for _, start_pos, _, chunk, substr_ok in rows:
                    assert substr_ok is True
                    chunk_bytes = chunk.encode("utf-8")
                    assert raw[start_pos - 1:start_pos - 1 + len(chunk_bytes)] == chunk_bytes
                    cp_pos = text.index(chunk) + 1
                    if start_pos > cp_pos:
                        saw_byte_offset_gt_char = True
                assert saw_byte_offset_gt_char
    finally:
        _admin(f"drop database {name} with (force)")


@needs_runtime
def test_no_symbol_key_left_in_cache(db):
    text = " ".join(reference_texts.SENTENCES * 4)
    with session(db) as c:
        c.execute("""create function pg_temp.symbols() returns int language plv8 as $$
            return Object.getOwnPropertySymbols(globalThis.__pgt2 || {}).length $$""")
        # Success paths: multi-chunk, single-chunk, blank, NULL.
        for t, limit in ((text, 64), ("short text", 64), ("   ", 64), (None, 64)):
            c.execute("select * from pgt_chunks(%s, %s, %s)", (RUNTIME_KEY, t, limit)).fetchall()
            assert one(c, "select pg_temp.symbols()") == 0
        # Error paths: inside try and before try.
        for limit, overlap, prefix in (
            (20, None, ""),
            (64, -1, ""),
            (64, 40, ""),
            (40, None, "word " * 15),
            (9999, None, ""),
            (None, None, "a" * 10001),
        ):
            with pytest.raises(psycopg.Error):
                c.execute("select * from pgt_chunks(%s, %s, %s, %s, %s)",
                          (RUNTIME_KEY, text, limit, overlap, prefix)).fetchall()
            assert one(c, "select pg_temp.symbols()") == 0


@needs_runtime
def test_timeout_stops_a_long_call(db):
    """Without SQL inside its loops, plv8 would notice a cancel only at the end."""
    with session(db) as c:
        one(c, "select pgt_load(%s)", RUNTIME_KEY)
        c.execute("set statement_timeout = '300ms'")
        t0 = time.monotonic()
        with pytest.raises(psycopg.errors.QueryCanceled):
            c.execute("select count(*) from pgt_chunks(%s, repeat('It is paid. ', 1000000))", (RUNTIME_KEY,))
        assert time.monotonic() - t0 < 3
        c.execute("set statement_timeout = 0")
        assert one(c, "select count(*) from pgt_chunks(%s, 'still works')", RUNTIME_KEY) == 1


@needs_runtime
def test_grant_survives_a_new_load(db):
    """Only the install that adds pgt_chunks takes it from PUBLIC."""
    f = "pgt_chunks(text,text,int,int,text)"
    with session(db) as c:
        c.execute("revoke execute on function pgt_tokenize(text, text) from public")
        c.execute(f"grant execute on function {f} to public")
    load(RUNTIME_KEY, dsn=db)
    with session(db) as c:
        assert one(c, "select has_function_privilege('public', %s, 'execute')", f)


@needs_runtime
def test_called_from_javascript_without_the_optional_arguments(db):
    with session(db) as c:
        c.execute("""create function pg_temp.f(k text, t text)
            returns table (idx int, start_pos int, tokens int, chunk text) language plv8 as $$
            plv8.find_function('pgt_chunks(text,text,int,int,text)')(k, t) $$""")
        text = "hello world. " * 300
        assert (c.execute("select * from pg_temp.f(%s, %s)", (RUNTIME_KEY, text)).fetchall()
                == c.execute("select * from pgt_chunks(%s, %s)", (RUNTIME_KEY, text)).fetchall())


# ------------------------------------------------------------------- 6. search

@each_weighted
def test_search_finds_sentence_past_limit(model):
    lang = registry.model(model.key)["languages"]
    is_e5 = "e5" in model.key
    pfx = "passage: " if is_e5 else ""
    qpfx = "query: " if is_e5 else ""

    if lang == "Portuguese":
        needle = "O vulcão submarino entrou em erupção perto do arquipélago e lançou cinzas sobre os barcos de pesca."
        query = "atividade vulcânica no oceano atingindo embarcações pesqueiras"
    else:
        needle = "The telescope on the mountain ridge discovered an icy comet orbiting beyond Neptune."
        query = "astronomical observation of a frozen celestial body in the outer solar system"

    # Build enough unrelated paragraphs from reference_texts.SENTENCES so the filler
    # alone exceeds model.maxn and pgt_embed(whole) truncates the needle away.
    paras = []
    i = 0
    while True:
        start = (i * 5) % len(reference_texts.SENTENCES)
        paras.append(" ".join(reference_texts.SENTENCES[start:start + 5]))
        i += 1
        filler = "\n\n".join(paras)
        if hf_lengths(model, [pfx + filler])[0] > model.maxn:
            break

    doc = filler + "\n\n" + needle + " " + reference_texts.SENTENCES[0]
    qvec = model.cur.execute("select pgt_embed(%s, %s)", (model.key, qpfx + query)).fetchone()[0]
    wvec = model.cur.execute("select pgt_embed(%s, %s)", (model.key, pfx + doc)).fetchone()[0]
    whole_cos = cosine_and_norm(qvec, wvec)[0]

    rows = model.cur.execute(
        "select idx, chunk, pgt_embed(%s, %s || chunk) "
        "from pgt_chunks(%s, %s, null, null, %s) order by idx",
        (model.key, pfx, model.key, doc, pfx),
    ).fetchall()
    assert len(rows) >= 2
    scored = [(cosine_and_norm(qvec, vec)[0], idx, chunk) for idx, chunk, vec in rows]
    best_cos, _, best_chunk = max(scored)

    assert needle in best_chunk, f"{model.key}: best chunk missed needle (whole={whole_cos:.3f}, best={best_cos:.3f})"
    assert best_cos > whole_cos + 0.05, (
        f"{model.key}: best chunk ({best_cos:.3f}) not clearly above whole doc ({whole_cos:.3f})"
    )
