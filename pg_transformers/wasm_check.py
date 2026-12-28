"""Check that kernel wasm files have the exports pgt_load needs.

kernel/build.sh runs this file on everything it builds, and load.py runs the
same check before it touches a database. Standard library only.

  python3 pg_transformers/wasm_check.py artifacts/all-minilm.wasm ...
"""
import sys

# what pgt_load, pgt_embed_ids and bench/node_wasm.js call
FUNCTIONS = ("rest_ptr", "qw_ptr", "ids_ptr", "out_ptr", "set_word_base", "set_wide_tile",
             "n_word_bytes", "n_rest_bytes", "n_qw_bytes", "max_tokens",
             "hidden", "prep", "forward")
MEMORY = "memory"
KINDS = {0: "function", 1: "table", 2: "memory", 3: "global", 4: "tag"}


def exports(wasm):
    """{name: kind} from the export section of a wasm binary."""
    if wasm[:8] != b"\0asm\1\0\0\0":
        raise ValueError("not a wasm 1.0 binary")
    pos = 8
    while pos < len(wasm):
        section = wasm[pos]
        size, start = _leb(wasm, pos + 1)
        if start + size > len(wasm):
            raise ValueError("truncated wasm binary")
        if section == 7:
            try:
                return _export_section(wasm, start)
            except IndexError:
                raise ValueError("truncated wasm binary") from None
        pos = start + size
    return {}


def missing(wasm):
    """Names pgt_load needs that this binary does not export (empty = good)."""
    found = exports(wasm)
    out = [n for n in FUNCTIONS if found.get(n) != "function"]
    if found.get(MEMORY) != "memory":
        out.append(MEMORY)
    return out


def _export_section(wasm, pos):
    found = {}
    count, pos = _leb(wasm, pos)
    for _ in range(count):
        length, pos = _leb(wasm, pos)
        name = wasm[pos:pos + length].decode("utf-8")
        kind = wasm[pos + length]
        _, pos = _leb(wasm, pos + length + 1)
        found[name] = KINDS.get(kind, "unknown")
    return found


def _leb(data, pos):
    value = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated wasm binary")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def main(paths):
    if not paths:
        print("usage: wasm_check.py <file.wasm> ...", file=sys.stderr)
        return 2
    bad = 0
    for path in paths:
        try:
            with open(path, "rb") as f:
                lost = missing(f.read())
        except (OSError, ValueError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            bad += 1
            continue
        if lost:
            print(f"{path}: missing exports: {', '.join(lost)}", file=sys.stderr)
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
