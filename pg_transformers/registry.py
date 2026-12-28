"""models.toml access + shared paths/DSN. The registry is the single source of
truth for model config; kernel/build.rs reads the same file."""
import os
import tomllib

# lowest cosine with the PyTorch embedding that pgt_load and verify accept, by
# `quant`, unless the entry sets min_cosine itself
MIN_COSINE = {None: 0.99999, "int8": 0.995}
# what an entry needs, its own or from its base, before a command can use it
FIELDS = ("hf_id", "vocab_size", "hidden", "layers", "intermediate", "max_tokens",
          "pos_offset", "pooling", "tokenizer")


class UserError(Exception):
    """Something the user can fix. The command line prints it without a traceback."""


def one_line(e):
    """The message of an error, for PostgreSQL ones with the detail and the hint
    but without the CONTEXT, which shows plv8 internals."""
    d = getattr(e, "diag", None)
    parts = [d.message_primary, d.message_detail, d.message_hint] if d and d.message_primary else [str(e)]
    return "; ".join(" ".join(p.split()) for p in parts if p)


def repo_root():
    return os.environ.get(
        "PGT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def registry_path():
    return os.path.join(repo_root(), "models.toml")

def artifacts_dir():
    d = os.environ.get("PGT_ARTIFACTS", os.path.join(repo_root(), "artifacts"))
    os.makedirs(d, exist_ok=True)
    return d

def sql_path():
    return os.path.join(repo_root(), "sql", "pg_transformers.sql")

def load_registry():
    try:
        with open(registry_path(), "rb") as f:
            raw = tomllib.load(f)
    except FileNotFoundError as e:
        raise UserError(f"{e.filename} not found. pg-transformers needs its repository: install it with "
                        "pip install -e from a clone, or set PGT_ROOT to one") from e
    except ValueError as e:
        raise UserError(f"{registry_path()} is not valid: {e}") from e
    # resolve `base = "<key>"` inheritance (variant entries, e.g. int8)
    reg = {}
    for k, m in raw.items():
        if "base" in m:
            if m["base"] not in raw:
                raise UserError(f"{k}.base = '{m['base']}' not in {registry_path()}")
            # min_cosine is not inherited: a limit for fp32 is too strict for int8
            reg[k] = {**raw[m["base"]], **m}
            if "min_cosine" not in m:
                reg[k].pop("min_cosine", None)
        else:
            reg[k] = dict(m)
        quant = reg[k].get("quant") or None
        if quant not in MIN_COSINE:
            raise UserError(f"{registry_path()}: {k}.quant is '{quant}'; only 'int8' is supported")
        reg[k].setdefault("min_cosine", MIN_COSINE[quant])
    return reg

def model(key):
    reg = load_registry()
    if key not in reg:
        raise UserError(f"model '{key}' not in {registry_path()} (have: {', '.join(reg)})")
    lost = [f for f in FIELDS if f not in reg[key]]
    if lost:
        raise UserError(f"{registry_path()}: {key} has no {', '.join(lost)}")
    return reg[key]

def default_dsn():
    return os.environ.get("PGT_DSN", "host=localhost port=5432 user=postgres dbname=postgres")
