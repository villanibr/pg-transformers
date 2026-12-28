"""Loading, upgrading and refusing models in a real database.

Each test works in its own database, created next to the one in $PGT_DSN and
dropped afterwards, so nothing here touches installed models. Needs the right
to create databases, and the artifacts of one small model (PGT_RUNTIME_MODEL,
default all-minilm-int8).
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import threading
import time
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


def _new_db(template="template0", options=""):
    name = "pgt_test_" + uuid.uuid4().hex[:12]
    _admin(f"create database {name} template {template} {options}")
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


def sign_artifacts(art):
    """Make meta.json agree with files that a test changed."""
    path = art / f"{KEY}_meta.json"
    meta = json.loads(path.read_text())
    meta["files"] = {n: hashlib.sha256((art / f"{KEY}_{n}").read_bytes()).hexdigest()
                     for n in meta["files"]}
    path.write_text(json.dumps(meta))


def sign_stored(conn):
    """Make the stored checksums agree with rows that a test changed, so that
    only the self-test can find the damage. Also a new digest."""
    conn.execute("""update pgt_model m set meta = meta || jsonb_build_object('digest', gen_random_uuid(),
        'sha256', jsonb_build_object(
          'wasm', encode(sha256(wasm), 'hex'), 'wasm_relaxed', encode(sha256(wasm_relaxed), 'hex'),
          'vocab', (select jsonb_object_agg(kind, encode(sha256(convert_to(data, 'UTF8')), 'hex'))
                    from pgt_vocab where key = m.key),
          'pgt_rest', (select jsonb_agg(encode(sha256(chunk), 'hex') order by idx) from pgt_rest where key = m.key),
          'pgt_word', (select jsonb_agg(encode(sha256(chunk), 'hex') order by idx) from pgt_word where key = m.key)))
        where key = %s""", (KEY,))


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
    assert cos >= float(registry.model(KEY)["min_cosine"]) and abs(norm - 1) < 1e-3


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
    """Overwrite bytes at an offset into all the chunks together."""
    idx, start = divmod(offset, loader.CHUNK)
    changed = conn.execute(
        f"update {table} set chunk = overlay(chunk placing %b from %s) where key=%s and idx=%s "
        "and substr(chunk, %s, %s) <> %b", (data, start + 1, KEY, idx, start + 1, len(data), data))
    assert changed.rowcount == 1, "nothing was damaged"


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


def damage_unused_word_row(c, meta):
    used = {i for t in meta["selftest"] for i in t["ids"]}
    row = meta["word_bytes"] // meta["V"]
    _overwrite(c, "pgt_word", next(i for i in range(meta["V"]) if i not in used) * row, b"\x55\xaa\x55")


def damage_late_position(c, meta):
    _overwrite(c, "pgt_rest", 4 * meta["H"] * (loader.SELFTEST_MAX_IDS + 5), b"\x55\x55\x55")


def damage_unused_piece(c, meta):
    c.execute("update pgt_vocab set data = replace(data, '\"contract\"', '\"cantract\"') where key=%s", (KEY,))


def damage_missing_chunk(c, meta):
    c.execute("delete from pgt_word where key=%s and idx=0", (KEY,))


def damage_no_checksums(c, meta):
    c.execute("update pgt_model set meta = meta - 'sha256' where key=%s", (KEY,))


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


@pytest.mark.parametrize("damage, message, signed", [
    # found by the checksums, also where the self-test does not look
    (damage_weights, "stored pgt_rest .* is damaged", False),
    (damage_late_position, "stored pgt_rest .* is damaged", False),
    (damage_short_weights, "stored pgt_rest .* is damaged", False),
    (damage_word_row, "stored pgt_word .* is damaged", False),
    (damage_unused_word_row, "stored pgt_word .* is damaged", False),
    (damage_missing_chunk, "stored pgt_word .* is damaged", False),
    (damage_wasm, "stored kernel .* is damaged", False),
    (damage_vocab, "stored tokenizer data .* is damaged", False),
    (damage_unused_piece, "stored tokenizer data .* is damaged", False),
    (damage_no_vocab, "no tokenizer data", False),
    (damage_no_selftest, "without a self-test", False),
    (damage_no_checksums, "without a self-test or checksums", False),
    (damage_format, "stored in format 1", False),
    # found by the other checks when the checksums agree
    (damage_weights, "cosine with the PyTorch embedding", True),
    (damage_nan, "instead of 1", True),
    (damage_word_row, "cosine with the PyTorch embedding", True),
    (damage_short_weights, "pgt_rest incomplete", True),
    (damage_wasm, "WebAssembly", True),
    (damage_vocab, "token ids differ", True),
])
def test_damaged_model_is_refused(db, damage, message, signed):
    with session(db) as c:
        damage(c, one(c, "select meta from pgt_model where key=%s", KEY))
        if signed:
            sign_stored(c)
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
        sign_stored(c)
        with pytest.raises(psycopg.Error, match="cosine"):
            c.execute("select pgt_load(%s)", (KEY,))
        assert_good(c)


def test_cancelled_load_leaves_a_usable_session(db):
    """plv8 crashes the server on the next call when a cancel arrives while it
    converts a stored value; pgt_load must not let it do that. Timeouts from
    2 ms to a whole load hit every query of it."""
    def reconnect():
        for _ in range(40):
            try:
                return session(db)
            except psycopg.OperationalError:   # the server restarts after a crash
                time.sleep(0.5)
        return session(db)

    with session(db) as c:
        t0 = time.monotonic()
        c.execute("select pgt_load(%s)", (KEY,))
        whole = 1000 * (time.monotonic() - t0)
    cancelled, crashed = 0, []
    for i in range(40):
        timeout = max(2, round(whole * i / 40))
        call = "select pgt_load(%s)" if i % 2 else "select pgt_embed(%s, 'some text')"
        with reconnect() as c:
            c.execute(f"set statement_timeout = {timeout}")
            try:
                c.execute(call, (KEY,))
                continue
            except psycopg.Error as e:
                # plv8 itself turns a cancel into "missing error text" now and
                # then, so the kind of error is not checked; a crash closes c
                if c.closed:
                    crashed.append((timeout, str(e).split("\n")[0]))
                    continue
                cancelled += 1
            try:
                c.execute("set statement_timeout = 0")
                assert_good(c)
                assert_good(c)
            except psycopg.OperationalError as e:
                crashed.append((timeout, str(e).split("\n")[0]))
    assert not crashed
    assert cancelled > 5


def test_cancelled_query_after_embedding_leaves_the_server_up(db):
    """plv8 3.2.5 as released fails this on PostgreSQL 19 on Arm: once a session has
    called plv8, a statement timeout crashes the whole server. See
    docker/plv8-pg19-signals.patch and https://github.com/plv8/plv8/issues/622."""
    with session(db) as other, session(db) as c:
        assert_good(c)
        c.execute("set statement_timeout = 50")
        for query in ("select pg_sleep(5)", "do $$ plv8.execute('select pg_sleep(5)') $$ language plv8"):
            with pytest.raises(psycopg.errors.QueryCanceled):
                c.execute(query)
        c.execute("set statement_timeout = 0")
        assert_good(c)
        other.execute("select pg_terminate_backend(%s)", (c.info.backend_pid,))
        with pytest.raises(psycopg.OperationalError):
            c.execute("select 1")
        assert_good(other)


def test_model_replaced_while_it_is_being_loaded(db):
    """Another session commits a new version after pgt_load read part of the
    old one. The session must end up with the new one, not with a mix."""
    result = []

    def reader():
        with session(db) as c:
            try:
                c.execute("select pgt_load(%s)", (KEY,))
                c.execute("""create function pg_temp.digest(k text) returns text language plv8 as
                             $$ return globalThis.__pgt2[k].meta.digest $$""")
                result.append(one(c, "select pg_temp.digest(%s)", KEY))
            except psycopg.Error as e:
                result.append(e)

    with session(db) as watch, psycopg.connect(db) as writer:
        writer.execute("lock table pgt_word in access exclusive mode")
        t = threading.Thread(target=reader)
        t.start()
        for _ in range(200):   # it has read pgt_model and pgt_rest, and waits for pgt_word
            if one(watch, "select count(*) from pg_locks where not granted "
                          "and relation = 'pgt_word'::regclass"):
                break
            time.sleep(0.05)
        else:
            pytest.fail("pgt_load did not wait for the lock")
        damage_unused_word_row(writer, one(writer, "select meta from pgt_model where key=%s", KEY))
        sign_stored(writer)
        want = one(writer, "select meta->>'digest' from pgt_model where key=%s", KEY)
        writer.commit()
        t.join(60)
    assert result == [want]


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
            c.execute("select pgt_tokenize(%s, null)", (KEY,))
        assert one(c, "select pgt_embed(%s, null)", KEY) is None
        # the limits themselves are fine, and errors do not spoil the session
        c.execute("select pgt_embed_ids(%s, %s::int[])", (KEY, [0, meta["V"] - 1]))
        c.execute("select pgt_embed_ids(%s, %s::int[])", (KEY, [good[1]] * meta["maxn"]))
        assert_good(c)


def test_search_can_use_an_index(db):
    """The planner never uses an index with a VOLATILE function. Built-in points
    stand in for pgvector, so that this also runs on a server without it."""
    with session(db) as c:
        c.execute("create table docs as select point(i, i) as p from generate_series(1, 1000) i")
        c.execute("create index on docs using gist (p)")
        c.execute("set enable_seqscan = off")
        embedding = f"pgt_embed('{KEY}', 'early termination')"
        for query in (f"(select point(e[1], e[2]) from {embedding} e)",
                      f"point(({embedding})[1], ({embedding})[2])"):
            plan = "\n".join(r[0] for r in c.execute(
                f"explain select p from docs order by p <-> {query} limit 5"))
            assert "Index" in plan and "Sort" not in plan, plan
            assert ("InitPlan" in plan) == query.startswith("(select"), plan
        assert dict(c.execute("""select proname, provolatile::text || proisstrict from pg_proc
            where proname in ('pgt_tokenize', 'pgt_embed_ids', 'pgt_embed')""").fetchall()) == {
            "pgt_tokenize": "sfalse", "pgt_embed_ids": "sfalse", "pgt_embed": "strue"}


def test_changed_weights_give_a_warning(db, art, capsys):
    load(KEY, dsn=db)
    assert "recompute" not in capsys.readouterr().out
    meta = json.loads((art / f"{KEY}_meta.json").read_text())
    word = bytearray((art / f"{KEY}_word.bin").read_bytes())
    word[-1] ^= 1       # the last piece, which the self-test does not use
    (art / f"{KEY}_word.bin").write_bytes(word)
    sign_artifacts(art)
    with pytest.raises(LoadError):
        load(KEY, dsn=db, skip_weights=True)
    assert "recompute" not in capsys.readouterr().out   # nothing was replaced
    load(KEY, dsn=db)
    out = capsys.readouterr().out
    assert "reconnect the sessions" in out and "recompute the embeddings" in out and meta["revision"] in out
    with session(db) as c:
        c.execute("update pgt_model set meta = meta - 'files'")   # as 0.3 stored it
    load(KEY, dsn=db)
    assert "docs/upgrading.md" in capsys.readouterr().out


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
              if k not in ("format", "selftest", "min_cosine", "digest", "files")}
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
        # passes the artifact check, fails the self-test
        with open(art / f"{KEY}_word.bin", "r+b") as f:
            f.write(b"\x55\xaa" * (os.path.getsize(f.name) // 2))
        sign_artifacts(art)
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


def test_upgrade_keeps_the_rights_of_application_roles(empty_db):
    """0.4 adds a function, and here PUBLIC gets no rights on new functions."""
    install_old(empty_db)
    role = "pgt_test_" + uuid.uuid4().hex[:12]
    _admin(f"create role {role}")
    try:
        with session(empty_db) as c:
            c.execute(f"""alter default privileges revoke execute on functions from public;
                revoke execute on all functions in schema public from public;
                grant execute on all functions in schema public to {role};
                grant select on pgt_model, pgt_rest, pgt_word, pgt_vocab to {role}""")
        load(KEY, dsn=empty_db)
        with session(empty_db) as c:
            c.execute(f"set role {role}")
            assert_good(c)
            c.execute("reset role")
            for f in ("pgt_load(text,text)", "pgt_parse_vocab(text)", "pgt_load_chunk(bytea,text)"):
                assert not one(c, "select has_function_privilege('public', %s, 'execute')", f)
            c.execute(f"drop owned by {role}")
    finally:
        _admin(f"drop role {role}")


def test_public_gets_no_rights_it_did_not_have(empty_db):
    """Like above, but with only the functions that exist locked down."""
    install_old(empty_db)
    with session(empty_db) as c:
        c.execute("revoke execute on all functions in schema public from public")
    load(KEY, dsn=empty_db)
    with session(empty_db) as c:
        for f in ("pgt_load(text,text)", "pgt_parse_vocab(text)", "pgt_load_chunk(bytea,text)"):
            assert not one(c, "select has_function_privilege('public', %s, 'execute')", f)


def test_security_definer_survives_an_upgrade(empty_db):
    """A role that may only call pgt_embed, and cannot read the tables."""
    install_old(empty_db)
    role = "pgt_test_" + uuid.uuid4().hex[:12]
    _admin(f"create role {role}")
    try:
        with session(empty_db) as c:
            c.execute(f"""alter function pgt_embed(text, text) security definer;
                revoke execute on all functions in schema public from public;
                grant execute on function pgt_embed(text, text) to {role}""")
        for _ in range(2):   # an upgrade from 0.3.3, then a reload
            load(KEY, dsn=empty_db)
            with session(empty_db) as c:
                assert one(c, "select count(*) from pg_proc where prosecdef and proname like 'pgt\\_%%'") == 1
                c.execute(f"set role {role}")
                assert_good(c)
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    c.execute("select 1 from pgt_model")
        with session(empty_db) as c:
            c.execute(f"drop owned by {role}")
    finally:
        _admin(f"drop role {role}")


@pytest.mark.parametrize("entry", ["pgt_embed_ids(text,int[])", "pgt_tokenize(text,text)"])
def test_role_with_few_functions_survives_an_upgrade(empty_db, entry):
    """0.3.3 let a role embed ids without the tokenizers, and the other way round."""
    install_old(empty_db)
    with session(empty_db) as c:
        rights = "select has_function_privilege('public', 'pgt_embed_ids(text,int[])', 'execute')"
        assert one(c, rights)
    tokenizer = "pgt_tok_spm" if registry.model(KEY)["tokenizer"] == "spm" else "pgt_tok_wordpiece"
    ref, role = refs()[0], "pgt_test_" + uuid.uuid4().hex[:12]
    _admin(f"create role {role}")

    def use():
        with session(empty_db) as c:
            c.execute(f"set role {role}")
            if "embed" in entry:
                vec = one(c, "select pgt_embed_ids(%s, %s)", KEY, ref["ids"])
                assert cosine_and_norm(vec, ref["emb"])[0] > 0.99
            else:
                assert one(c, "select pgt_tokenize(%s, %s)", KEY, ref["text"]) == ref["ids"]
    try:
        with session(empty_db) as c:
            c.execute(f"""revoke execute on all functions in schema public from public;
                grant execute on function pgt_load(text,text), {entry} to {role};
                grant select on pgt_model, pgt_rest, pgt_word, pgt_vocab to {role}""")
            if "tokenize" in entry:
                c.execute(f"grant execute on function {tokenizer}(text,text) to {role}")
        use()
        load(KEY, dsn=empty_db)
        use()
        with session(empty_db) as c:
            assert not one(c, rights)
            others = [f for f in ("pgt_embed_ids(text,int[])", f"{tokenizer}(text,text)", "pgt_tokenize(text,text)")
                      if one(c, "select has_function_privilege(%s, %s, 'execute')", role, f)]
            assert others == ([entry] if "embed" in entry else [f"{tokenizer}(text,text)", entry])
            c.execute(f"drop owned by {role}")
    finally:
        _admin(f"drop role {role}")


def test_upgrade_leaves_other_functions_alone(empty_db):
    """An application's own pgt_embed(text) keeps its settings."""
    install_old(empty_db)
    with session(empty_db) as c:
        c.execute("create function pgt_embed(t text) returns text language sql set work_mem = '8MB' as 'select t'")
        # names that the package looks up
        for name in ("pgt_parse_vocab", "pgt_tok_wordpiece", "pgt_tok_spm", "pgt_tokenize", "pgt_embed_ids"):
            c.execute(f"create function {name}(j jsonb) returns jsonb language sql as 'select j'")
    load(KEY, dsn=empty_db)
    with session(empty_db) as c:
        assert one(c, "select proconfig from pg_proc where oid = 'pgt_embed(text)'::regprocedure") == ["work_mem=8MB"]
        assert_good(c)


def test_model_in_self_test_is_out_of_reach(db):
    """A cancel can stop pgt_load before it removes the model it was testing."""
    with session(db) as c:
        c.execute("""create function pg_temp.leave() returns text language plv8 as $$
            var cache = globalThis.__pgt2; cache[Symbol('x')] = { left: 1 };
            return Object.getOwnPropertySymbols(cache).length $$;
            create function pg_temp.left_over() returns int language plv8 as $$
            return Object.getOwnPropertySymbols(globalThis.__pgt2).length $$""")
        assert_good(c)
        assert one(c, "select pg_temp.left_over()") == 0
        assert "Symbol(mkey)" in one(c, "select prosrc from pg_proc where proname = 'pgt_load'")
        c.execute("select pg_temp.leave()")
        c.execute("update pgt_model set meta = meta || '{\"digest\": \"new\"}' where key = %s", (KEY,))
        assert one(c, "select pgt_load(%s)", KEY).startswith("loaded")
        assert one(c, "select pg_temp.left_over()") == 0


@pytest.mark.parametrize("path", ["''", "pg_catalog", "pg_temp, public"])
def test_search_path_of_the_caller_does_not_matter(db, path):
    with session(db) as c:
        for table in ("pgt_model", "pgt_rest", "pgt_word", "pgt_vocab"):
            c.execute(f"create temp table {table} (like public.{table})")   # empty
        c.execute(f"set search_path = {path}")
        ref = refs()[0]
        vec = one(c, "select public.pgt_embed(%s, %s)", KEY, ref["text"])
        assert cosine_and_norm(vec, ref["emb"])[0] > 0.99
        assert one(c, "select public.pgt_load(%s)", KEY).startswith("already loaded")


def test_install_in_another_schema(empty_db):
    with session(empty_db) as c:
        c.execute("create schema \"My schema\"")
    dsn = conninfo.make_conninfo(empty_db, options="-c search_path=\"My\\ schema\"")
    load(KEY, dsn=dsn)
    with session(empty_db) as c:
        ref = refs()[0]
        vec = one(c, 'select "My schema".pgt_embed(%s, %s)', KEY, ref["text"])
        assert cosine_and_norm(vec, ref["emb"])[0] > 0.99


def test_a_load_does_not_hold_the_weights_twice(db):
    """plv8 keeps query results until the function ends, so chunks must not be
    query results: with bge-m3 that would be 2.2GB more."""
    peak = r"select substring(pg_read_file('/proc/self/status') from 'VmHWM:\s+(\d+)')::int / 1024"
    n = 24
    query = '''plv8.execute("select pgt_load_chunk(c, encode(sha256(c), 'hex')) from (select chunk || ''::bytea as c from " +
          "(select chunk from " + tbl + " where key=$1 order by idx offset 0) a offset 0) b", [mkey]);'''
    with session(db) as c:
        # the test below measures a copy of this query, so it has to be the one in use
        assert query in one(c, "select prosrc from pg_proc where proname = 'pgt_load'")
        c.execute("create table big (key text, idx int, chunk bytea, primary key (key, idx))")
        c.execute("alter table big alter chunk set storage external")
        c.execute("insert into big select 'x', i, convert_to(repeat('0123456789abcdef', 1048576), 'UTF8') "
                  "from generate_series(1, %s) i", (n,))
    with session(db) as c:
        c.execute("select pgt_load(%s)", (KEY,))
        before = one(c, peak)
        c.execute("""create function pg_temp.run() returns int language plv8 as $$
            var n = 0, tbl = 'big', mkey = 'x';
            globalThis.__pgt2_sink = function (c) { n += c.length || c.byteLength; };
            QUERY
            delete globalThis.__pgt2_sink; return n $$""".replace("QUERY", query))
        assert one(c, "select pg_temp.run()") == n * 2 ** 24
        assert one(c, peak) - before < n * 16 / 2   # MB


def test_old_models_are_dropped_before_the_new_one_loads(db):
    """A session that crosses the upgrade must not hold both in memory."""
    with session(db) as c:
        c.execute("""create function pg_temp.set_old() returns void language plv8 as
                     $$ globalThis.__pgt = { some: 1 } $$;
                     create function pg_temp.has_old() returns bool language plv8 as
                     $$ return Object.keys(globalThis.__pgt || {}).length > 0 $$""")
        c.execute("select pg_temp.set_old()")
        assert one(c, "select pg_temp.has_old()")
        c.execute("delete from pgt_rest")
        with pytest.raises(psycopg.Error, match="is damaged"):
            c.execute("select pgt_load(%s)", (KEY,))
        assert not one(c, "select pg_temp.has_old()")


def test_old_function_that_runs_during_the_upgrade_gets_a_clear_error(db):
    """pgt_tokenize of 0.3.3 calls pgt_load by name and gets the new one."""
    with open(OLD_SQL, encoding="utf-8") as f:
        sql = f.read()
    start = sql.index("CREATE OR REPLACE FUNCTION pgt_tokenize(")
    old = sql[start:sql.index("$js$;", start) + 5].replace(" pgt_tokenize(", " pg_temp.old_tokenize(")
    with session(db) as c:
        c.execute(old)
        for _ in range(2):
            with pytest.raises(psycopg.Error, match="replaced while this call was running"):
                c.execute("select pg_temp.old_tokenize(%s, 'some text')", (KEY,))
        assert_good(c)


def test_tokenizer_function_called_by_an_old_one(db):
    """pgt_tokenize of 0.3.3, running while the upgrade is committed, has the
    model in the old cache and then calls the new pgt_tok_* function."""
    with session(db) as c:
        kinds = [r[0] for r in c.execute("select kind from pgt_vocab where key=%s", (KEY,))]
        function = "pgt_tok_spm" if "spm" in kinds else "pgt_tok_wordpiece"
        assert one(c, f"select {function}(%s, %s)", KEY, refs()[0]["text"]) == refs()[0]["ids"]


def test_sql_ascii_database():
    name = _new_db(options="encoding 'SQL_ASCII' locale 'C'")
    try:
        dsn = conninfo.make_conninfo(_dsn(name), client_encoding="UTF8")
        load(KEY, dsn=dsn)
        with session(dsn) as c:
            for ref in refs()[::9]:
                assert_good(c, ref)
    finally:
        _admin(f"drop database {name} with (force)")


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
        damage_unused_word_row(c, one(c, "select meta from pgt_model where key=%s", KEY))
        sign_stored(c)
        one(c, "select pgt_load(%s)", KEY)  # the self-test alone cannot see it
    with pytest.raises(LoadError, match="pgt_word differ"):
        load(KEY, dsn=db, skip_weights=True)
    load(KEY, dsn=db)
    load(KEY, dsn=db, skip_weights=True)


def test_identical_weights_are_not_written_again(db, art, capsys):
    def rows(table):
        with session(db) as c:
            return c.execute(f"select idx, ctid::text, xmin::text from {table} order by idx").fetchall()
    rest, word = rows("pgt_rest"), rows("pgt_word")
    load(KEY, dsn=db)
    assert (rows("pgt_rest"), rows("pgt_word")) == (rest, word)
    assert capsys.readouterr().out.count("keeping them") == 2
    # one table changed: only that one is written
    _damage_file(art, "word.bin", 5_000_000)
    sign_artifacts(art)
    load(KEY, dsn=db)
    assert rows("pgt_rest") == rest and rows("pgt_word") != word
    # a chunk is missing: all of them come back
    with session(db) as c:
        c.execute("delete from pgt_rest where idx = 0")
    load(KEY, dsn=db)
    with session(db) as c:
        assert_good(c)


def test_weights_that_postgresql_cannot_read_are_replaced(db, monkeypatch, capsys):
    """As with a damaged disk page: the statement that reads them fails."""
    stored_sums, calls = loader._stored_sums, []

    def fail_first(cur, m, table):
        calls.append(table)
        if calls.count(table) == 1:
            cur.execute("do $$ begin raise exception 'unexpected chunk number' using errcode = 'XX001'; end $$")
        return stored_sums(cur, m, table)
    monkeypatch.setattr(loader, "_stored_sums", fail_first)
    with pytest.raises(LoadError, match="load without --skip-weights"):
        load(KEY, dsn=db, skip_weights=True)
    calls.clear()
    load(KEY, dsn=db)
    out = capsys.readouterr().out
    assert "cannot be read (unexpected chunk number)" in out and out.count(" chunks") == 2
    with session(db) as c:
        assert_good(c)


def test_stored_weights_may_have_other_chunk_sizes(empty_db, monkeypatch):
    monkeypatch.setattr(loader, "CHUNK", 5_000_011)
    load(KEY, dsn=empty_db)
    monkeypatch.undo()
    with session(empty_db) as c:
        chunks = one(c, "select count(*) from pgt_word")
    assert chunks > 1
    load(KEY, dsn=empty_db, skip_weights=True)
    load(KEY, dsn=empty_db)
    with session(empty_db) as c:
        assert one(c, "select count(*) from pgt_word") == chunks   # not written again
        assert_good(c)


def _edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    data = change(data) or data
    path.write_text(json.dumps(data), encoding="utf-8")


def _damage_file(art, name, offset):
    with open(art / f"{KEY}_{name}", "r+b") as f:
        f.seek(offset)
        f.write(b"\x55\x55\x55")


def _cut_refs(art):
    _edit_json(art / f"{KEY}_refs.json", lambda r: r[:40])
    sign_artifacts(art)


@pytest.mark.parametrize("break_it, message", [
    (lambda a: (a / f"{KEY}_word.bin").unlink(), "missing artifact"),
    (lambda a: os.truncate(a / f"{KEY}_rest.bin", 1000), "has 1000 bytes"),
    (lambda a: (a / f"{KEY}.wasm").write_bytes(b"\0asm\1\0\0\0"), "does not export"),
    (lambda a: _edit_json(a / f"{KEY}_meta.json", lambda m: m.pop("format") and None), "format 1"),
    (_cut_refs, "decomposed accents"),
    # same size, and outside what the self-test uses: positions from 32 on
    (lambda a: _damage_file(a, "rest.bin", 4 * 384 * 40), "rest.bin is damaged"),
    (lambda a: _damage_file(a, "word.bin", 5_000_000), "word.bin is damaged"),
    (lambda a: _edit_json(a / f"{KEY}_refs.json", lambda r: r[:-1]), "refs.json is damaged"),
    (lambda a: _edit_json(a / f"{KEY}_meta.json", lambda m: m.pop("files") and None), "has no files"),
    (lambda a: _edit_json(a / f"{KEY}_meta.json", lambda m: m.update(key="other-model")), "has key = 'other-model'"),
    (lambda a: _edit_json(a / f"{KEY}_meta.json", lambda m: m.update(hf_id="x/y")), "has hf_id = 'x/y'"),
    (lambda a: shutil.copyfile(a / f"{KEY}.wasm", a / f"{KEY}.relaxed.wasm"), "is the same as"),
], ids=["no-weights", "short-weights", "wasm-exports", "old-format", "no-decomposed-text",
        "damaged-weights", "damaged-words", "damaged-refs", "no-checksums",
        "other-key", "other-hf-model", "relaxed-is-baseline"])
def test_bad_artifacts_stop_before_the_database(art, break_it, message):
    break_it(art)
    with pytest.raises(LoadError, match=message):
        load(KEY, dsn="host=127.0.0.1 port=1 connect_timeout=1")  # never reached


def test_file_changed_during_the_load(empty_db, art, monkeypatch):
    """For example by an export that runs at the same time."""
    store = loader._store

    def change_then_store(*args):
        _damage_file(art, "word.bin", 5_000_000)
        return store(*args)
    monkeypatch.setattr(loader, "_store", change_then_store)
    with pytest.raises(LoadError, match="pgt_word differ from the artifacts"):
        load(KEY, dsn=empty_db)


def test_file_emptied_during_the_load(empty_db, art, monkeypatch):
    store = loader._store

    def empty_then_store(*args):
        os.truncate(art / f"{KEY}_word.bin", 0)
        return store(*args)
    monkeypatch.setattr(loader, "_store", empty_then_store)
    with pytest.raises(LoadError, match="pgt_word differ from the artifacts"):
        load(KEY, dsn=empty_db)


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
