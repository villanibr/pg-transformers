"""Runs the SQL of the README's two search sections, in order, in a new database.

Needs pgvector, and the artifacts of the model that the README uses."""
import os
import re
import sys

import psycopg
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from pg_transformers import registry
from pg_transformers.load import load
from test_runtime import empty_db

KEY = "all-minilm"
CONTRACTS = {
    1: "The supplier delivers the goods to the warehouse of the buyer within thirty days.",
    2: "Either party may end this agreement before its term with sixty days of notice.",
    3: "The tenant pays the rent on the fifth day of each month by bank transfer.",
    4: None,
}
ABOUT_TERMINATION = 2     # what the README searches for

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(registry.artifacts_dir(), f"{KEY}_meta.json")),
    reason=f"no artifacts for {KEY}")


def statements(title):
    """The SQL statements of one README section."""
    with open(os.path.join(os.path.dirname(HERE), "README.md"), encoding="utf-8") as f:
        section = re.search(rf"^## {title}\n(.*?)^## ", f.read(), re.M | re.S)[1]
    sql = "\n".join(re.findall(r"^```sql\n(.*?)^```", section, re.M | re.S))
    # a statement ends at a semicolon, except inside a $$ body
    found = re.findall(r"(?:\$\$.*?\$\$|[^;$])+;", re.sub(r"--.*", "", sql), re.S)
    return [s.strip() for s in found]


def run(conn, title):
    """Run a section; return the rows of its last statement, the search."""
    for sql in statements(title):
        cursor = conn.execute(sql)
    rows = cursor.fetchall()
    conn.execute("set enable_seqscan = off")
    plan = "\n".join(r[0] for r in conn.execute("explain " + sql))
    conn.execute("reset enable_seqscan")
    assert re.search(r"Index Scan using \w+_embedding_idx", plan), plan
    return rows


def test_search_examples(empty_db):
    with psycopg.connect(empty_db, autocommit=True) as c:
        if not c.execute("select 1 from pg_available_extensions where name = 'vector'").fetchone():
            pytest.skip("the server does not have pgvector")
        load(KEY, dsn=empty_db)
        c.execute("create table contracts (id bigint primary key, body text)")
        insert = "insert into contracts values (%s, %s)"
        c.cursor().executemany(insert, CONTRACTS.items())

        assert [r[0] for r in run(c, "Search over your own table")][0] == ABOUT_TERMINATION
        assert c.execute("select array_agg(id) from contracts where embedding is null").fetchone()[0] == [4]

        assert run(c, "Long documents")[0][0] == ABOUT_TERMINATION
        chunked = "select array_agg(distinct contract_id order by contract_id) from contract_chunks"
        assert c.execute(chunked).fetchone()[0] == [1, 2, 3]

        # from here on the triggers do it
        c.execute(insert, (5, CONTRACTS[1]))
        c.execute("update contracts set body = null where id = 1")
        assert c.execute("select embedding is not null from contracts where id = 5").fetchone()[0]
        assert c.execute("select embedding is null from contracts where id = 1").fetchone()[0]
        assert c.execute(chunked).fetchone()[0] == [2, 3, 5]
