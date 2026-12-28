"""Check that CI tests the database and the kernels it thinks it tests.

The suite passes on any plv8 and with either kernel flavor, so a wrong image
tag or a missing relaxed kernel would go unnoticed, and so would a missing
pgvector, because the README test then skips itself. This fails when the
PostgreSQL or plv8 version is not the expected one, when there is no pgvector,
or when pgt_load picks another flavor than the one this plv8 and CPU should get.

  python .github/scripts/check_database.py --pg 17 --plv8 3.2.5 --fp32 relaxed --int8 relaxed KEY...
"""
import argparse
import sys

import psycopg

from pg_transformers import registry


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pg", required=True, help="PostgreSQL major version")
    p.add_argument("--plv8", required=True)
    p.add_argument("--fp32", required=True, choices=["baseline", "relaxed"])
    p.add_argument("--int8", required=True, choices=["baseline", "relaxed"])
    p.add_argument("keys", nargs="+")
    a = p.parse_args()

    failed = False
    with psycopg.connect(registry.default_dsn(), autocommit=True) as conn:
        server, plv8 = conn.execute("select version(), plv8_version()").fetchone()
        print(server)
        print(f"plv8 {plv8}, expected {a.plv8}")
        failed |= plv8 != a.plv8
        major = str(conn.info.server_version // 10000)
        print(f"PostgreSQL {major}, expected {a.pg}")
        failed |= major != a.pg
        vector = conn.execute("""select max(default_version) from pg_available_extensions
                                 where name = 'vector'""").fetchone()[0]
        print(f"pgvector {vector}")
        failed |= vector is None
        for key in a.keys:
            want = a.int8 if registry.model(key).get("quant") == "int8" else a.fp32
            loaded = conn.execute("select pgt_load(%s)", (key,)).fetchone()[0]
            got = "relaxed" if "relaxed" in loaded else "baseline"
            print(f"{loaded}: {got}, expected {want}")
            failed |= got != want
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
