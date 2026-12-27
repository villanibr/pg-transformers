"""Loading, upgrading and refusing models in a real database.

Each test works in its own database, created next to the one in $PGT_DSN and
dropped afterwards, so nothing here touches installed models. Needs the right
to create databases, and the artifacts of one small model (PGT_RUNTIME_MODEL,
default all-minilm-int8).
"""
import json
import os
import shutil
import struct
import sys
import unicodedata
import uuid

import psycopg
import pytest
from psycopg import conninfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pg_transformers import load as loader
from pg_transformers import registry
from pg_transformers.load import LoadError, load
from pg_transformers.verify import cosine_and_norm

KEY = os.environ.get("PGT_RUNTIME_MODEL", "all-minilm-int8")
OLD_SQL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                       "pg_transformers_0_3_3.sql")
ART = registry.artifacts_dir()
META = os.path.join(ART, f"{KEY}_meta.json")

pytestmark = pytest.mark.skipif(not os.path.exists(META), reason=f"no artifacts for {KEY}")


def _dsn(db):
    return conninfo.make_conninfo(registry.default_dsn(), dbname=db)


def _admin(sql):
    with psycopg.connect(registry.default_dsn(), autocommit=True) as c:
        c.execute(sql)


def _new_db(template="template0"):
    name = "pgt_test_" + uuid.uuid4().hex[:12]
    _admin(f"create database {name} template {template}")
    return name


@pytest.fixture(scope="module")
def loaded_template():
    """A database with KEY loaded; tests copy it."""
    name = _new_db()
    try:
        load(KEY, dsn=_dsn(name))
        yield name
    finally:
        _admin(f"drop database {name} with (force)")


@pytest.fixture
def db(loaded_template):
    name = _new_db(loaded_template)
    yield _dsn(name)
    _admin(f"drop database {name} with (force)")


@pytest.fixture
def empty_db():
    name = _new_db()
    yield _dsn(name)
    _admin(f"drop database {name} with (force)")


@pytest.fixture
def art(tmp_path, monkeypatch):
    """A copy of the model's artifacts that a test may damage."""
    for f in os.listdir(ART):
        if f.startswith((KEY + "_", KEY + ".")):
            shutil.copyfile(os.path.join(ART, f), tmp_path / f)
    monkeypatch.setenv("PGT_ARTIFACTS", str(tmp_path))
    return tmp_path


def session(dsn):
    return psycopg.connect(dsn, autocommit=True)


def one(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


def refs():
    with open(os.path.join(ART, f"{KEY}_refs.json"), encoding="utf-8") as f:
        return json.load(f)


def assert_good(conn, ref=None):
    ref = ref or refs()[0]
    cos, norm = cosine_and_norm(one(conn, "select pgt_embed(%s,%s)", KEY, ref["text"]), ref["emb"])
    assert cos >= float(registry.model(KEY).get("min_cosine", 0.999)) and abs(norm - 1) < 1e-3


def cached_keys(conn):
    conn.execute("""create or replace function pg_temp.cached() returns text language plv8 as
                    $$ return JSON.stringify(Object.keys(globalThis.__pgt2 || {})) $$""")
    return json.loads(one(conn, "select pg_temp.cached()"))


# --- a good load -----------------------------------------------------------

@pytest.mark.parametrize("flavor", ["baseline", "auto"])
def test_embeds_match_reference(db, flavor):
    with session(db) as c:
        if flavor == "baseline":
            assert "simd128" in one(c, "select pgt_load(%s,'baseline')", KEY)
        for ref in refs()[::9]:
            assert_good(c, ref)
        assert cached_keys(c) == [KEY]


def test_selftest_has_plain_and_decomposed_text(db):
    with session(db) as c:
        meta = one(c, "select meta from pgt_model where key=%s", KEY)
    texts = [t["text"] for t in meta["selftest"]]
    assert len(texts) >= 2
    assert any("\u0301" in t or "\u0303" in t for t in texts)


# --- pgt_load refuses damaged models ----------------------------------------

def _overwrite(conn, table, offset, data):
    """Overwrite bytes of the model's first chunk."""
    conn.execute(f"update {table} set chunk = overlay(chunk placing %b from %s) "
                 f"where key=%s and idx=0", (data, offset + 1, KEY))


def damage_weights(c, meta):
    _overwrite(c, "pgt_rest", meta["rest_bytes"], bytes(meta["H"] ** 2) if meta["qw_bytes"]
               else bytes(4 * meta["H"] ** 2))


def damage_nan(c, meta):
    # LayerNorm of the embeddings: after the positions and the type row
    offset = 4 * meta["H"] * (meta["maxn"] + meta["pos_offset"] + 1)
    _overwrite(c, "pgt_rest", offset, struct.pack("<f", float("nan")))


def damage_word_row(c, meta):
    row = meta["word_bytes"] // meta["V"]
    token = meta["selftest"][0]["ids"][3]
    _overwrite(c, "pgt_word", token * row, bytes([0x55, 0xAA] * (row // 2)))


def damage_short_weights(c, meta):
    c.execute("update pgt_rest set chunk = substr(chunk, 1, length(chunk) - 1) "
              "where key=%s and idx = (select max(idx) from pgt_rest where key=%s)", (KEY, KEY))


def damage_wasm(c, meta):
    c.execute("update pgt_model set wasm = substr(wasm, 1, length(wasm) / 2), "
              "wasm_relaxed = substr(wasm_relaxed, 1, length(wasm_relaxed) / 2) where key=%s", (KEY,))


def damage_vocab(c, meta):
    kind, data = c.execute("select kind, data from pgt_vocab where key=%s "
                           "and kind in ('wordpiece', 'spm')", (KEY,)).fetchone()
    # point every piece one id further
    v = json.loads(data)
    v["pieces"].insert(0, None)
    if kind == "spm":
        v["scores"].insert(0, 0)
    c.execute("update pgt_vocab set data=%s where key=%s and kind=%s", (json.dumps(v), KEY, kind))


def damage_no_vocab(c, meta):
    c.execute("delete from pgt_vocab where key=%s", (KEY,))


def damage_no_selftest(c, meta):
    c.execute("update pgt_model set meta = meta - 'selftest' where key=%s", (KEY,))


def damage_format(c, meta):
    c.execute("update pgt_model set meta = meta - 'format' where key=%s", (KEY,))


@pytest.mark.parametrize("damage, message", [
    (damage_weights, "cosine with the PyTorch embedding"),
    (damage_nan, "instead of 1"),
    (damage_word_row, "cosine with the PyTorch embedding"),
    (damage_short_weights, "pgt_rest incomplete"),
    (damage_wasm, "WebAssembly"),
    (damage_vocab, "token ids differ"),
    (damage_no_vocab, "no tokenizer data"),
    (damage_no_selftest, "without a self-test"),
    (damage_format, "stored in format 1"),
])
def test_damaged_model_is_refused(db, damage, message):
    with session(db) as c:
        damage(c, one(c, "select meta from pgt_model where key=%s", KEY))
        for call in ("select pgt_load(%s)", "select pgt_embed(%s, 'some text')"):
            with pytest.raises(psycopg.Error, match=message):
                c.execute(call, (KEY,))
        assert cached_keys(c) == []  # neither the model nor the candidate stays


def test_unknown_model_and_flavor(db):
    with session(db) as c:
        with pytest.raises(psycopg.Error, match="no model 'nope'"):
            c.execute("select pgt_embed('nope', 'x')")
        with pytest.raises(psycopg.Error, match="unknown flavor"):
            c.execute("select pgt_load(%s, 'fast')", (KEY,))


def test_failed_reload_keeps_the_loaded_copy(db):
    with session(db) as c:
        assert_good(c)
        damage_weights(c, one(c, "select meta from pgt_model where key=%s", KEY))
        c.execute("""update pgt_model set meta = meta || '{"digest": "other"}' where key=%s""", (KEY,))
        with pytest.raises(psycopg.Error, match="cosine"):
            c.execute("select pgt_load(%s)", (KEY,))
        assert_good(c)


# --- pgt_embed_ids refuses bad input -----------------------------------------

def test_bad_ids(db):
    with open(META) as f:
        meta = json.load(f)
    with session(db) as c:
        good = refs()[0]["ids"]
        for ids, message in [
                (None, "NULL or empty"), ([], "NULL or empty"),
                ([good[0], None, good[-1]], "id null at position 2"),
                ([good[0], -1], "id -1 at position 2"),
                ([meta["V"]], f"id {meta['V']} at position 1"),
                ([good[1]] * (meta["maxn"] + 1), "takes at most")]:
            with pytest.raises(psycopg.Error, match=message):
                c.execute("select pgt_embed_ids(%s, %s::int[])", (KEY, ids))
        with pytest.raises(psycopg.Error, match="text is NULL"):
            c.execute("select pgt_embed(%s, null)", (KEY,))
        # the limits themselves are fine, and errors do not spoil the session
        c.execute("select pgt_embed_ids(%s, %s::int[])", (KEY, [0, meta["V"] - 1]))
        c.execute("select pgt_embed_ids(%s, %s::int[])", (KEY, [good[1]] * meta["maxn"]))
        assert_good(c)


# --- upgrades from 0.3 --------------------------------------------------------

def old_vocab(vocab):
    """The tokenizer data in the layout of 0.3.3, good enough for plain text.
    Returns (rows, meta fields)."""
    new = {kind: json.loads(data) for kind, data in vocab.items()}
    if "spm" in new:
        s = new["spm"]
        rows = {"spm": {"score": dict(zip(s["pieces"], s["scores"])),
                        "piece_id": {p: i for i, p in enumerate(s["pieces"])},
                        "min_score": min(s["scores"]), "fairseq_offset": 0,
                        "unk_id": s["unk_id"], "cls_id": s["cls_id"], "sep_id": s["sep_id"]},
                "nfkc": {str(ord(k)): v for k, v in new["nfkc"]["map"].items() if len(k) == 1}}
        lower = False
    else:
        w = new["wordpiece"]
        rows = {"wordpiece": {"vocab": {p: i for i, p in enumerate(w["pieces"]) if p is not None},
                              "cls": w["cls"], "sep": w["sep"], "unk": w["unk"]}}
        lower = w["chars"]["map"].get(str(ord("A"))) == "a"
        if lower:
            fold = {c: "".join(x for x in unicodedata.normalize("NFD", chr(c))
                               if unicodedata.category(x) != "Mn") for c in range(1, 0x3000)}
            rows["fold"] = {str(c): f for c, f in fold.items() if f != chr(c)}
    return {k: json.dumps(v) for k, v in rows.items()}, {"do_lower_case": lower}


def install_old(dsn, key=KEY):
    """An install as 0.3.3 left it: its SQL file, format 1 data, same weights."""
    with open(OLD_SQL, encoding="utf-8") as f:
        sql = f.read()
    # kernels no longer export __heap_base, which 0.3.3 needs
    line = "var heapBase = ex.__heap_base ? ex.__heap_base.value : ex.__heap_base;"
    assert sql.count(line) == 1
    sql = sql.replace(line, "var heapBase = ex.memory.buffer.byteLength;")
    m = loader._Artifacts(KEY)
    m.key = key
    m.meta = {k: v for k, v in m.meta.items()
              if k not in ("format", "selftest", "min_cosine", "digest")}
    m.vocab, flags = old_vocab(m.vocab)
    m.meta.update(flags)
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(sql)
        loader._store(cur, m, skip_weights=False)


def functions(conn):
    return conn.execute("select proname, md5(prosrc) from pg_proc where proname like 'pgt\\_%' "
                        "order by 1").fetchall()


def test_failed_upgrade_leaves_old_install_working(empty_db, art):
    install_old(empty_db)
    with session(empty_db) as opened:
        before = one(opened, "select pgt_embed(%s, 'some text')", KEY)
        old_functions = functions(opened)
        assert_good(opened)
        # passes the artifact check (same size), fails the self-test
        with open(art / f"{KEY}_word.bin", "r+b") as f:
            f.write(b"\x55\xaa" * (os.path.getsize(f.name) // 2))
        with pytest.raises(LoadError, match="self-test"):
            load(KEY, dsn=empty_db)
        assert functions(opened) == old_functions
        assert one(opened, "select pgt_embed(%s, 'some text')", KEY) == before
        with session(empty_db) as fresh:
            assert one(fresh, "select pgt_embed(%s, 'some text')", KEY) == before


@pytest.mark.parametrize("skip_weights", [False, True])
def test_open_session_across_the_upgrade(empty_db, skip_weights):
    install_old(empty_db)
    with session(empty_db) as opened:
        assert_good(opened)
        load(KEY, dsn=empty_db, skip_weights=skip_weights)
        assert_good(opened)   # new functions, so it loads the new model
        assert cached_keys(opened) == [KEY]
        assert one(opened, "select pgt_load(%s)", KEY).startswith("already loaded")


def test_pgt_load_notices_a_new_version(db):
    with session(db) as c:
        assert_good(c)
        assert one(c, "select pgt_load(%s)", KEY).startswith("already loaded")
        c.execute("""update pgt_model set meta = meta || '{"digest": "newer"}' where key=%s""", (KEY,))
        assert one(c, "select pgt_load(%s)", KEY).startswith("loaded")


def test_other_old_models_block_the_load(empty_db):
    install_old(empty_db, key="legacy-model")
    with pytest.raises(LoadError, match="legacy-model"):
        load(KEY, dsn=empty_db)
    with session(empty_db) as c:
        assert one(c, "select count(*) from pgt_model where key=%s", KEY) == 0
        c.execute("select pgt_embed('legacy-model', 'some text')")
    load(KEY, dsn=empty_db, allow_stale_models=True)
    with session(empty_db) as c:
        assert_good(c)
        with pytest.raises(psycopg.Error, match="stored in format 1"):
            c.execute("select pgt_embed('legacy-model', 'some text')")


def test_selftest_selection():
    def ref(text, n=8):
        return {"text": text, "ids": list(range(n)), "emb": [1.0]}
    plain, marks, pad = ref("plain"), ref("cafe\u0301"), ref("a <pad> b")
    assert loader.selftest([plain, marks, pad], 128) == [plain, marks]
    assert loader.selftest([plain, marks, pad], 512, pos_offset=2) == [plain, marks, pad]
    for given, message in [([marks], "plain"), ([plain], "decomposed"), ([plain, marks], "<pad>"),
                           ([plain, ref("cafe\u0301", 500), pad], "decomposed")]:
        with pytest.raises(LoadError, match=message):
            loader.selftest(given, 512, pos_offset=2)


# --- load.py checks ------------------------------------------------------------

def test_skip_weights_compares_stored_weights(db):
    load(KEY, dsn=db, skip_weights=True)
    with session(db) as c:
        meta = one(c, "select meta from pgt_model where key=%s", KEY)
        # one byte of a word row the self-test does not use
        used = {i for t in meta["selftest"] for i in t["ids"]}
        row = meta["word_bytes"] // meta["V"]
        _overwrite(c, "pgt_word", next(i for i in range(meta["V"]) if i not in used) * row, b"\x55")
        one(c, "select pgt_load(%s)", KEY)  # the self-test alone cannot see it
    with pytest.raises(LoadError, match="pgt_word differ"):
        load(KEY, dsn=db, skip_weights=True)
    load(KEY, dsn=db)
    load(KEY, dsn=db, skip_weights=True)


def test_skip_weights_accepts_other_chunk_sizes(db, monkeypatch):
    monkeypatch.setattr(loader, "CHUNK", 5_000_011)
    load(KEY, dsn=db, skip_weights=True)
    load(KEY, dsn=db)
    monkeypatch.undo()
    load(KEY, dsn=db, skip_weights=True)
    with session(db) as c:
        assert_good(c)


def _edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    data = change(data) or data
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("break_it, message", [
    (lambda a: (a / f"{KEY}_word.bin").unlink(), "missing artifact"),
    (lambda a: os.truncate(a / f"{KEY}_rest.bin", 1000), "has 1000 bytes"),
    (lambda a: (a / f"{KEY}.wasm").write_bytes(b"\0asm\1\0\0\0"), "does not export"),
    (lambda a: _edit_json(a / f"{KEY}_meta.json", lambda m: m.pop("format") and None), "format 1"),
    (lambda a: _edit_json(a / f"{KEY}_refs.json", lambda r: r[:40]), "decomposed accents"),
], ids=["no-weights", "short-weights", "wasm-exports", "old-format", "no-decomposed-text"])
def test_bad_artifacts_stop_before_the_database(art, break_it, message):
    break_it(art)
    with pytest.raises(LoadError, match=message):
        load(KEY, dsn="host=127.0.0.1 port=1 connect_timeout=1")  # never reached


def test_one_bad_model_stops_the_whole_command(empty_db, art):
    with pytest.raises(LoadError, match="not-exported"):
        load([KEY, "not-exported"], dsn=empty_db)
    with session(empty_db) as c:
        assert functions(c) == []


def test_a_running_load_does_not_block_readers(db):
    with psycopg.connect(db) as loading:
        with open(registry.sql_path(), encoding="utf-8") as f:
            loading.execute(f.read())
        with session(db) as reader:
            reader.execute("set lock_timeout = '3s'")
            assert_good(reader)
        loading.rollback()
