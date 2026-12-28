"""Load exported artifacts into a PostgreSQL database.

Creates or replaces the pgt_* tables and functions (sql/pg_transformers.sql),
stores each model's wasm, meta, weight chunks and tokenizer data, and runs
pgt_load() on it, which includes the model's self-test. Needs only psycopg and
the artifacts (no ML deps).

What a load guarantees:

- The artifacts are checked before the database is touched. Weights, tokenizer
  data and reference texts must have the sha256 that export wrote in meta.json.
- Everything happens in ONE transaction, for all the models of the command. If
  any step fails, the database keeps the functions and models it had. The price
  is disk space: old and new rows exist side by side until the commit, and
  vacuum frees the old ones later.
- Weights that are already stored, byte for byte, stay where they are. With
  skip_weights, a load that would have to write weights stops instead.
- Before the commit, the sha256 of every stored chunk is compared with the
  artifact, also for weights that stayed. The checksums go into
  pgt_model.meta, and pgt_load checks every value it reads against them, in
  every session.

The SQL functions are shared by all models of a database, and the current ones
refuse models stored in an older format. So a load that would leave such models
behind stops and lists them, unless the same command upgrades them too or
allow_stale_models is set. With that flag they stay stored, but every call on
them is an error until they are loaded again.

A session that already loaded a model keeps that copy until it reconnects or
calls pgt_load(key), which sees that the stored model changed.
"""
import hashlib
import json
import os
import unicodedata

import psycopg

from . import registry, wasm_check

FORMAT = 2                # meta.format written by export; pgt_load checks it too
CHUNK = 32 * 1024 * 1024  # bytea chunk size; pgt_load reads one at a time
WEIGHT_FILES = {"pgt_rest": "rest.bin", "pgt_word": "word.bin"}
SELFTEST_MAX_IDS = 32     # the self-test runs in every session, so keep it short


class LoadError(registry.UserError):
    """The load was refused; nothing in the database changed."""


def load(keys, dsn=None, skip_weights=False, allow_stale_models=False):
    keys = [keys] if isinstance(keys, str) else list(dict.fromkeys(keys))
    models = [_Artifacts(k) for k in keys]
    # leaving the block commits; an exception rolls everything back
    with psycopg.connect(dsn or registry.default_dsn()) as conn, conn.cursor() as cur:
        # two loads at once would fail on each other's function replacements
        cur.execute("select pg_advisory_xact_lock(hashtext('pg-transformers load'))")
        with open(registry.sql_path(), encoding="utf-8") as f:
            cur.execute(f.read())
        warnings = _check_stale(cur, keys, allow_stale_models)
        for m in models:
            warnings += _vectors_changed(cur, m)
            kept = _store(cur, m, skip_weights)
            _check_stored(cur, m, kept)   # adds the checksums to m.meta
            cur.execute("update pgt_model set meta=%s where key=%s", (_dump(m.meta), m.key))
            try:
                cur.execute("select pgt_load(%s)", (m.key,))
            except psycopg.Error as e:
                raise LoadError(f"{m.key}: {registry.one_line(e)}") from e
            print(cur.fetchone()[0])
            # one copy at a time: big models would add up in this backend
            cur.execute("do $$ globalThis.__pgt2 = {}; $$ language plv8")
    for w in warnings:   # only now is the replacement certain
        print(f"  warning: {w}")


def selftest(refs, maxn, pos_offset=0):
    """Pick the self-test texts from the reference list: one plain text, one
    with decomposed accents (base letter + combining mark) and, for XLM-R
    position numbering, one that spells out "<pad>": kernels built before 0.4
    number the tokens after it wrongly, and no other text shows it."""
    short = [r for r in refs if 5 < len(r["ids"]) <= min(SELFTEST_MAX_IDS, maxn - 1)]

    def richest(rs):  # more distinct tokens cover more of the word table
        return max(rs, key=lambda r: len(set(r["ids"])))

    def decomposed(r):
        t = r["text"]
        return any(map(unicodedata.combining, t)) and unicodedata.normalize("NFC", t) != t

    pad = [r for r in short if "<pad>" in r["text"]]
    marks = [r for r in short if decomposed(r) and r not in pad]
    plain = [r for r in short if not decomposed(r) and r not in pad]
    needed = [("plain words", plain), ("decomposed accents", marks)]
    if pos_offset:
        needed.append(('a literal "<pad>"', pad))
    for what, found in needed:
        if not found:
            raise LoadError(f"no short reference text with {what} for the self-test; "
                            "export the model again")
    return [{k: richest(found)[k] for k in ("text", "ids", "emb")} for _, found in needed]


class _Artifacts:
    """One exported model, checked, with the sha256 of everything to store."""

    def __init__(self, key):
        self.key = key
        art = registry.artifacts_dir()
        self.path = lambda name: os.path.join(art, name)
        try:
            self.meta = json.loads(self._read(f"{key}_meta.json"))
            self._check_meta()
            self.wasm = self._wasm(f"{key}.wasm")
            relaxed = f"{key}.relaxed.wasm"
            self.wasm_relaxed = (self._wasm(relaxed)
                                 if os.path.exists(self.path(relaxed)) else None)
            self.vocab = {kind: self._read(name) for kind, name in vocab_files(key, self.meta)}
            if self.wasm_relaxed == self.wasm:
                raise ValueError(f"{relaxed} is the same as {key}.wasm; build both again with kernel/build.sh")
            self.weights = {t: self.path(f"{key}_{name}") for t, name in WEIGHT_FILES.items()}
            refs = self._read(f"{key}_refs.json")
            self._check_sizes()
            self.chunks = {}
            found = {"refs.json": _sha(refs), **{f"{k}.json": _sha(v) for k, v in self.vocab.items()}}
            for table, path in self.weights.items():
                self.chunks[table], found[WEIGHT_FILES[table]] = _file_hashes(path)
            self._check_files(found)
            for data in self.vocab.values():
                json.loads(data)
            refs = json.loads(refs)
        except FileNotFoundError as e:
            raise LoadError(f"{key}: missing artifact {e.filename}; run kernel/build.sh "
                            f"{key} and pg-transformers export {key}") from e
        except ValueError as e:  # includes broken JSON and UTF-8
            raise LoadError(f"{key}: broken artifact: {e}") from e
        self.meta["selftest"] = selftest(refs, self.meta["maxn"], self.meta["pos_offset"])
        self.meta["min_cosine"] = float(registry.model(key)["min_cosine"])
        self.meta["digest"] = self._digest()

    def _read(self, name, mode="r"):
        with open(self.path(name), mode, encoding=None if "b" in mode else "utf-8") as f:
            return f.read()

    def _wasm(self, name):
        data = self._read(name, "rb")
        lost = wasm_check.missing(data)
        if lost:
            raise ValueError(f"{name} does not export {', '.join(lost)}; "
                             f"build it again with kernel/build.sh")
        return data

    def _check_meta(self):
        if self.meta.get("format") != FORMAT:
            raise LoadError(
                f"{self.key}: the artifacts are in format {self.meta.get('format', 1)}, this "
                f"version needs format {FORMAT}; run pg-transformers export {self.key} again")
        lost = [k for k in ("V", "H", "maxn", "pos_offset", "tokenizer", "word_bytes", "rest_bytes", "qw_bytes",
                            "files") if k not in self.meta]
        if lost:
            raise ValueError(f"meta.json has no {', '.join(lost)}; run pg-transformers export {self.key} again")
        # files of another model, or exported before models.toml changed
        reg = registry.model(self.key)
        want = {"key": self.key, "hf_id": reg["hf_id"], "V": reg["vocab_size"], "H": reg["hidden"],
                "L": reg["layers"], "I": reg["intermediate"], "maxn": reg["max_tokens"],
                "pos_offset": reg["pos_offset"], "pool_cls": reg["pooling"] == "cls",
                "tokenizer": reg["tokenizer"], "quant": reg.get("quant") or None}
        if reg.get("revision"):
            want["revision"] = reg["revision"]
        for k, v in want.items():
            if self.meta.get(k) != v:
                raise ValueError(f"meta.json has {k} = {self.meta.get(k)!r}, models.toml says {v!r}; "
                                 f"run pg-transformers export {self.key} again")

    def _check_sizes(self):
        want = {"pgt_word": self.meta["word_bytes"],
                "pgt_rest": self.meta["rest_bytes"] + self.meta["qw_bytes"]}
        for table, path in self.weights.items():
            size = os.path.getsize(path)
            if size != want[table]:
                raise ValueError(f"{path} has {size} bytes, meta.json says {want[table]}")

    def _check_files(self, found):
        """The self-test covers a small part of the weights, so a damaged copy
        has to be found here. found has the sha256 of what was read."""
        for name in artifact_files(self.meta):
            if found[name] != self.meta["files"].get(name):
                path = self.path(f"{self.key}_{name}")
                raise ValueError(f"{path} is damaged: its sha256 is not the one that export "
                                 f"recorded in meta.json; copy it or export {self.key} again")

    def _digest(self):
        """Changes when anything stored for the model changes, so pgt_load can
        tell a cached copy from the stored one."""
        parts = [_dump(self.meta, sort_keys=True), _sha(self.wasm),
                 _sha(self.wasm_relaxed), sorted((k, _sha(v)) for k, v in self.vocab.items()),
                 self.chunks]
        return _sha(json.dumps(parts, sort_keys=True))


def vocab_kinds(meta):
    return ("spm", "nfkc") if meta["tokenizer"] == "spm" else ("wordpiece",)


def vocab_files(key, meta):
    """(pgt_vocab.kind, artifact file) for each tokenizer data file."""
    return [(kind, f"{key}_{kind}.json") for kind in vocab_kinds(meta)]


def artifact_files(meta):
    """The files whose sha256 export records in meta["files"], without the
    "{key}_" in front. The wasm is not among them, because
    kernel/build.sh makes it, often after the export."""
    return ["word.bin", "rest.bin", "refs.json"] + [f"{kind}.json" for kind in vocab_kinds(meta)]


def _check_stale(cur, keys, allow):
    cur.execute("select key from pgt_model where key <> all(%s) "
                "and coalesce(meta->>'format', '1') <> %s order by key", (keys, str(FORMAT)))
    stale = [r[0] for r in cur.fetchall()]
    if not stale:
        return []
    names = " ".join(stale)
    if not allow:
        raise LoadError(
            f"this database also holds models in an older format, which would stop working: "
            f"{names}. Export them again and load everything in one command (pg-transformers "
            f"load {' '.join(keys)} {names}), or pass --allow-stale-models")
    return [f"these models stop working until you load them again: {names}"]


def _vectors_changed(cur, m):
    """[warning] when stored embeddings may not match the new model, else [].
    Nothing else would tell: the new model passes its own checks."""
    cur.execute("select meta->'files', meta->>'revision' from pgt_model where key=%s", (m.key,))
    row = cur.fetchone()
    if row is None:
        return []
    old, revision = row
    if not old:
        return [f"{m.key} was stored by a release before 0.4; docs/upgrading.md says which "
                "embeddings made with it to recompute"]
    if all(old.get(n) == m.meta["files"][n] for n in artifact_files(m.meta) if n != "refs.json"):
        return []
    return [f"the weights or the tokenizer of {m.key} changed (revision {revision}, now "
            f"{m.meta.get('revision')}); reconnect the sessions that use it, then recompute "
            "the embeddings made with it"]


def _store(cur, m, skip_weights):
    """Returns {table: checksums} of the weights that were already there."""
    cur.execute("delete from pgt_model where key=%s", (m.key,))
    cur.execute("insert into pgt_model (key, wasm, meta, wasm_relaxed) values (%s,%b,%s,%b)",
                (m.key, m.wasm, _dump(m.meta), m.wasm_relaxed))
    cur.execute("delete from pgt_vocab where key=%s", (m.key,))
    for kind, data in m.vocab.items():
        cur.execute("insert into pgt_vocab (key, kind, data) values (%s,%s,%s)",
                    (m.key, kind, data))
    kept = {}
    for table, path in m.weights.items():
        try:
            with cur.connection.transaction():   # a savepoint
                kept[table] = _stored_sums(cur, m, table)
        except psycopg.InternalError as e:   # damaged on disk, PostgreSQL cannot read it
            print(f"  {table}: the stored weights cannot be read ({registry.one_line(e)})")
            kept[table] = None
        if skip_weights:
            continue   # _check_stored refuses other weights
        if kept[table]:
            print(f"  {table}: the stored weights are the same, keeping them")
            continue
        cur.execute(f"delete from {table} where key=%s", (m.key,))
        with open(path, "rb") as f:
            count = 0
            while data := f.read(CHUNK):
                cur.execute(f"insert into {table} (key, idx, chunk) values (%s,%s,%b)",
                            (m.key, count, data))
                count += 1
        print(f"  {table}: {os.path.getsize(path)/1e6:.0f}MB in {count} chunks")
        del kept[table]
    return kept


def _check_stored(cur, m, kept):
    """Compare what the database holds with the artifacts, chunk by chunk, and
    keep the checksums, cut as stored, in m.meta["sha256"] for pgt_load. kept
    is what _store returned: weights that it has already compared."""
    sums = {"wasm": _sha(m.wasm), "wasm_relaxed": _sha(m.wasm_relaxed),
            "vocab": {k: _sha(v) for k, v in m.vocab.items()}}
    cur.execute("select sha256(wasm), sha256(wasm_relaxed) from pgt_model where key=%s", (m.key,))
    bad = [name for name, got, want in zip(("wasm", "relaxed wasm"), cur.fetchone(),
                                           (sums["wasm"], sums["wasm_relaxed"])) if _hex(got) != want]
    cur.execute("select kind, sha256(convert_to(data, 'UTF8')) from pgt_vocab where key=%s",
                (m.key,))
    if {k: _hex(h) for k, h in cur.fetchall()} != sums["vocab"]:
        bad.append("tokenizer data")
    for table in m.weights:
        sums[table] = kept[table] if table in kept else _stored_sums(cur, m, table)
        if not sums[table]:
            bad.append(table)
    if bad:
        raise LoadError(f"{m.key}: the stored {', '.join(bad)} differ from the artifacts"
                        + ("; load without --skip-weights" if {*bad} & {*m.weights} else ""))
    m.meta["sha256"] = sums


def _stored_sums(cur, m, table):
    """The sha256 of every stored chunk, or None when the chunks together are
    not the artifact."""
    cur.execute(f"select octet_length(chunk), sha256(chunk) from {table} "
                f"where key=%s order by idx", (m.key,))
    stored = [(size, _hex(h)) for size, h in cur.fetchall()]
    if stored != m.chunks[table]:
        # weights stored earlier may be cut at other sizes; hash the file the same
        # way, and all of it again, because it may have changed since the first check
        path, sizes = m.weights[table], [size or 0 for size, _ in stored]
        if (sum(sizes) != os.path.getsize(path)
                or _file_hashes(path, sizes) != (stored, m.meta["files"][WEIGHT_FILES[table]])):
            return None
    return [h for _, h in stored]


def _file_hashes(path, sizes=None):
    """([(bytes, sha256)] of consecutive pieces, sha256 of all of them), from one
    read of the file. The pieces have CHUNK bytes by default."""
    out, whole = [], hashlib.sha256()
    with open(path, "rb") as f:
        for size in iter(lambda: CHUNK, None) if sizes is None else sizes:
            data = f.read(size)
            if sizes is None and not data:
                break
            out.append((len(data), _sha(data)))
            whole.update(data)
    return out, whole.hexdigest()


def _dump(meta, **options):
    # plain UTF-8: a database in SQL_ASCII refuses \u escapes in jsonb
    return json.dumps(meta, ensure_ascii=False, **options)


def _sha(data):
    if data is None:
        return None
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _hex(digest):
    return None if digest is None else bytes(digest).hex()
