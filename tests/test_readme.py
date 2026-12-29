"""Runs the SQL of the README's three search sections, in order, in a new database.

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
    # the number that the merged search looks for; nothing else in common with "early termination"
    3: "Contract 2024/0817. The tenant pays the rent on the fifth day of each month by bank transfer.",
    4: None,
    # too long for the model, which does not see the last paragraph
    5: " ".join(f"The rent of month {i} is due on day five and is paid by bank transfer." for i in range(30))
       + "\n\n" + "Early termination. The tenant may terminate this contract early. " * 10,
}
# the README searches for "early termination"
BEST_BY_WHOLE_TEXT, BEST_BY_CHUNK, BEST_BY_NUMBER = 2, 5, 3

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(registry.artifacts_dir(), f"{KEY}_meta.json")),
    reason=f"no artifacts for {KEY}")


def statements(title, path="README.md"):
    """The SQL statements of one section of a document."""
    with open(os.path.join(os.path.dirname(HERE), path), encoding="utf-8") as f:
        section = re.search(rf"^## {title}\n(.*?)(?=^## |\Z)", f.read(), re.M | re.S)[1]
    sql = "\n".join(re.findall(r"^ *``` *sql *\n(.*?)^ *```", section, re.M | re.S | re.I))
    # a statement ends at a semicolon, except inside a $$ body
    parts = re.split(r"((?:\$\$.*?\$\$|[^;$])+;)", re.sub(r"--.*", "", sql), flags=re.S)
    assert not "".join(parts[::2]).strip(), parts[::2]     # nothing is left over
    return [s.strip() for s in parts[1::2]]


def run(conn, title, indexes=("embedding",)):
    """Run a section; return the rows of its last statement, the search, which must be able to use the indexes."""
    for sql in statements(title):
        cursor = conn.execute(sql)
    rows = cursor.fetchall()
    conn.execute("set enable_seqscan = off")
    plan = "\n".join(r[0] for r in conn.execute("explain " + sql))
    conn.execute("reset enable_seqscan")
    for column in indexes:
        assert re.search(rf"Index Scan (using|on) \w+_{column}_idx", plan), plan
    return rows


def test_search_examples(empty_db):
    with psycopg.connect(empty_db, autocommit=True) as c:
        if not c.execute("select 1 from pg_available_extensions where name = 'vector'").fetchone():
            pytest.skip("the server does not have pgvector")
        load(KEY, dsn=empty_db)
        c.execute("create table contracts (id bigint primary key, body text)")
        insert = "insert into contracts values (%s, %s)"
        c.cursor().executemany(insert, CONTRACTS.items())

        assert [r[0] for r in run(c, "Search over your own table")][0] == BEST_BY_WHOLE_TEXT
        assert c.execute("select array_agg(id) from contracts where embedding is null").fetchone()[0] == [4]

        contract, start_pos, chunk = run(c, "Long documents")[0][:3]
        assert contract == BEST_BY_CHUNK and start_pos > 1 and "Early termination" in chunk

        merged = statements("Searching by meaning and by words")[-1]
        found = [r[0] for r in run(c, "Searching by meaning and by words", ("embedding", "words"))]
        assert {BEST_BY_CHUNK, BEST_BY_NUMBER} <= set(found[:2]) and len(found) == 5

        def search(text):
            literal = "null::text" if text is None else "'" + text.replace("'", "''") + "'"
            return [r[:2] for r in c.execute(merged.replace("'early termination 2024/0817'", literal))]

        assert search("2024/0817")[0][0] == BEST_BY_NUMBER
        assert search("tenant's & (early | 'termination') \\ !")[0][0] == BEST_BY_CHUNK
        assert search(None) == []
        by_meaning = c.execute("select contract_id, start_pos from contract_chunks "
                               "order by embedding <=> pgt_embed(%s, 'the of')::vector limit 5", (KEY,)).fetchall()
        assert search("the of") == by_meaning      # only stop words: no word to look for

        pieces = "select json_object_agg(contract_id, n) from " \
                 "(select contract_id, count(*) as n from contract_chunks group by 1) t"
        n = c.execute(pieces).fetchone()[0]
        assert n.pop("5") > 2 and n == {"1": 1, "2": 1, "3": 1}

        # from here on the triggers do it
        c.execute(insert, (6, CONTRACTS[5]))
        c.execute("update contracts set body = %s where id = 5", (CONTRACTS[1],))
        c.execute("update contracts set body = null where id = 1")
        assert c.execute("select array_agg(id order by id) from contracts where embedding is null"
                         ).fetchone()[0] == [1, 4]
        n = c.execute(pieces).fetchone()[0]
        assert n.pop("6") > 2 and n == {"2": 1, "3": 1, "5": 1}
