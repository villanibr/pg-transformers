"""pg-transformers command line.

  pg-transformers export <key>...            HF model -> artifacts/
  pg-transformers load <key>... --dsn ...    artifacts -> database
  pg-transformers verify <key>... --dsn ...  in-DB parity vs ground truth
  pg-transformers probe --dsn ...            can this PostgreSQL run us?

DSN defaults to $PGT_DSN or localhost:5432.
"""
import argparse
import os
import sys

import psycopg

from . import registry


def main(argv=None):
    p = argparse.ArgumentParser(prog="pg-transformers", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    keys_help = f"model key(s) from {registry.registry_path()}"
    pe = sub.add_parser("export", help="HF model -> artifacts/")
    pe.add_argument("keys", nargs="+", help=keys_help)

    pl = sub.add_parser("load", help="artifacts -> database",
                        description="Load models in one transaction: all of them or none. "
                                    "If anything fails, the database stays as it was.")
    pl.add_argument("keys", nargs="+", help=keys_help)
    pl.add_argument("--dsn", default=None)
    pl.add_argument("--skip-weights", action="store_true",
                    help="stop with an error if weights would have to be written; "
                         "identical ones are never written again")
    pl.add_argument("--allow-stale-models", action="store_true",
                    help="load even if the database holds other models in an older "
                         "format; those stop working until you load them again")

    pv = sub.add_parser("verify", help="in-DB parity vs exported ground truth")
    pv.add_argument("keys", nargs="+", help=keys_help)
    pv.add_argument("--dsn", default=None)
    pv.add_argument("--refs-emb", type=int, default=0,
                    help="subsample embed loops to N refs (0 = all; tokenizer always all)")
    pv.add_argument("--thru-long", type=int, default=20)
    pv.add_argument("--thru-short", type=int, default=40)
    pv.add_argument("--flavor", choices=["baseline", "relaxed"], default=None,
                    help="force a kernel flavor (default: auto-detect)")

    pp = sub.add_parser("probe", help="capability check for a database")
    pp.add_argument("--dsn", default=None)

    a = p.parse_args(argv)
    try:
        for k in getattr(a, "keys", ()):   # a typo in the last key should not cost an export
            registry.model(k)
        ok = _run(a)
    except (registry.UserError, psycopg.Error, OSError) as e:
        sys.exit(f"error: {registry.one_line(e)}")
    sys.exit(0 if ok else 1)


def _run(a):
    """Run the command; False when verify or probe printed a FAIL."""
    if a.cmd == "export":
        from .export import export
        try:
            for k in a.keys:
                export(k)
        except ImportError as e:
            raise registry.UserError(f"{e}; export needs more packages than the other commands: "
                                     "pip install -e '.[export]'") from e
    elif a.cmd == "load":
        from .load import LoadError, load
        try:
            load(a.keys, dsn=a.dsn, skip_weights=a.skip_weights,
                 allow_stale_models=a.allow_stale_models)
        except LoadError as e:
            raise registry.UserError(f"load failed, the database was not changed: {e}") from e
    elif a.cmd == "verify":
        from .verify import verify
        return all([verify(k, dsn=a.dsn, refs_emb=a.refs_emb, thru_long=a.thru_long,
                           thru_short=a.thru_short, flavor=a.flavor) for k in a.keys])
    elif a.cmd == "probe":
        registry.load_registry()   # says what is wrong when the repository is missing
        with open(os.path.join(registry.repo_root(), "sql", "probe.sql"), encoding="utf-8") as f:
            sql = f.read()
        # utf8: psycopg gives bytes, not text, when the encoding is SQL_ASCII
        conn = psycopg.connect(a.dsn or registry.default_dsn(), autocommit=True, client_encoding="utf8")
        cur = conn.cursor()
        cur.execute(sql)  # multi-statement; walk every result set
        ok = True
        while True:
            if cur.description:
                for row in cur.fetchall():
                    text = "\n".join(str(c) for c in row)
                    print(text)
                    ok &= not any(line.startswith("FAIL ") for line in text.splitlines())
            if not cur.nextset():
                break
        conn.close()
        return ok
    return True


if __name__ == "__main__":
    main()
