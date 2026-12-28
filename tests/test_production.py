"""Runs the SQL of docs/production.md in a new database, as the roles it is about."""
import json
import os
import time
import uuid

import psycopg
import pytest
from psycopg import conninfo, errors

from test_readme import statements
from test_runtime import _admin, empty_db, session

from pg_transformers import registry
from pg_transformers.load import load

GUIDE = os.path.join("docs", "production.md")
REMOVED, KEPT = "all-minilm", "all-minilm-int8"     # the guide removes the first
TABLES = "pgt_model", "pgt_vocab", "pgt_word", "pgt_rest"

pytestmark = pytest.mark.skipif(
    not all(os.path.exists(os.path.join(registry.artifacts_dir(), f"{k}_meta.json")) for k in (REMOVED, KEPT)),
    reason=f"no artifacts for {REMOVED} and {KEPT}")


@pytest.fixture
def run():
    """Runs a section of the guide. Roles belong to the whole server, so each
    test gets its own names for the two in the guide."""
    suffix = "_" + uuid.uuid4().hex[:12]

    def named(sql):
        return sql.replace("pgt_user", "pgt_user" + suffix).replace("website", "website" + suffix)

    def run_section(conn, title):
        return [conn.execute(named(sql)) for sql in statements(title, GUIDE)]

    run_section.named = named
    _admin(named("create role website login"))
    yield run_section
    _admin(named("drop role if exists website, pgt_user"))


@pytest.fixture
def guide_db(run, empty_db):
    """After the first section of the guide."""
    load([REMOVED, KEPT], dsn=empty_db)
    with session(empty_db) as c:
        c.execute("alter default privileges revoke execute on functions from public")
        run(c, "Who may use the models")
    yield empty_db
    with session(empty_db) as c:
        c.execute(run.named("drop owned by website, pgt_user"))


def embeds(conn, key=REMOVED):
    return len(conn.execute("select pgt_embed(%s, 'early termination')", (key,)).fetchone()[0]) == 384


def as_website(dsn, run):
    return session(conninfo.make_conninfo(dsn, options=run.named("-c role=website")))


def loaded(conn):
    """The models that this connection holds for its current role."""
    conn.execute("""do $$ plv8.execute("select set_config('pgt.test', $1, false)",
                    [JSON.stringify(Object.keys(globalThis.__pgt2 || {}))]) $$ language plv8""")
    return json.loads(conn.execute("select current_setting('pgt.test')").fetchone()[0])


def test_application_role_can_search_and_nothing_else(guide_db, run):
    load(REMOVED, dsn=guide_db)     # keeps the rights
    with as_website(guide_db, run) as c:
        assert embeds(c)
        assert c.execute("select count(*) from pgt_chunks('all-minilm', 'one two')").fetchone()[0] == 1
        for table in TABLES:
            for sql in (f"delete from {table}", f"truncate {table}", f"update {table} set key = 'x'",
                        f"insert into {table} (key) values ('x')", f"drop table {table}"):
                with pytest.raises(errors.InsufficientPrivilege):
                    c.execute(sql)
        with pytest.raises(errors.InsufficientPrivilege):
            c.execute("alter function pgt_embed(text, text) rename to x")


def test_execute_rights_are_enough_where_public_has_none(guide_db, run):
    with session(guide_db) as c:
        c.execute("revoke execute on all functions in schema public from public")
    with as_website(guide_db, run) as c:
        assert embeds(c)
        c.execute("select * from pgt_chunks('all-minilm', 'one two')")


def test_model_survives_the_reset_of_a_pooler(guide_db):
    with session(guide_db) as c:
        assert embeds(c)
        c.execute("discard all")
        assert loaded(c) == [REMOVED]


def test_roles_of_one_connection_share_a_model(guide_db, run):
    with session(guide_db) as c:
        assert embeds(c)
        c.execute(run.named("set role website"))
        assert loaded(c) == []      # so this role would load a second copy
        c.execute("reset role")
        run(c, "Connections that switch roles")
    with session(guide_db) as c:
        c.execute(run.named("revoke select on pgt_model, pgt_vocab, pgt_word, pgt_rest from pgt_user"))
        c.execute(run.named("set role website"))
        assert embeds(c)
        assert loaded(c) == []
        c.execute("reset role")
        assert loaded(c) == [REMOVED]


def test_remove_a_model(guide_db, run):
    with session(guide_db) as c, session(guide_db) as open_session:
        assert embeds(open_session)
        c.execute("""create function search_old() returns float4[] language sql
                     as $$ select pgt_embed('all-minilm', 'x') $$""")
        c.execute("""create function search_new() returns float4[] language sql
                     as $$ select pgt_embed('all-minilm-int8', 'x') $$""")
        c.execute("create view old_view as select pgt_embed('all-minilm', 'x')")
        size = "select pg_database_size(current_database())"
        before = c.execute(size).fetchone()[0]

        sizes, used_by = [r.fetchall() for r in run(c, "Removing a model")[:2]]
        assert [r[0] for r in sizes] == [REMOVED, KEPT]
        assert sorted(r[0] for r in used_by) == ["old_view", "search_old()"]

        for table in TABLES:
            assert c.execute(f"select distinct key from {table}").fetchall() == [(KEPT,)]
        vacuum, _ = statements("Removing a model", GUIDE)[-2:]
        for _ in range(20):     # autovacuum may hold on to the old rows, as the guide says
            freed = before - c.execute(size).fetchone()[0]
            if freed > 80e6:    # the model has 90 MB of weights
                break
            time.sleep(1)
            c.execute(vacuum)
        assert freed > 80e6
        assert embeds(open_session)                               # as the guide warns
    with session(guide_db) as c:
        assert embeds(c, KEPT)
        with pytest.raises(psycopg.Error, match="no model 'all-minilm' in pgt_model"):
            embeds(c)
