"""Character data for the plv8 tokenizers, read out of the installed HuggingFace
tokenizers library.

plv8 is built with reduced ICU, so String.prototype.normalize, toLowerCase on
non-ASCII text and Unicode regex classes are missing or wrong there. All
character knowledge therefore ships as data. The data is measured here by
running the library's own normalizers and pre-tokenizers over every code point,
not taken from Python's unicodedata: the library mixes tables from several
Unicode versions, and only its own answers give the same token ids.

- wordpiece_chars(): BertNormalizer + BertPreTokenizer
- charsmap_entries(): the replacement table inside a Precompiled normalizer
- grapheme_classes(): the grapheme cluster rules Precompiled applies
- whitespace(): the characters WhitespaceSplit splits on
"""
import struct
import unicodedata

# every code point a PostgreSQL text can hold
CODE_POINTS = [c for c in range(1, 0x110000) if not 0xD800 <= c <= 0xDFFF]
_BATCH = 50_000

# flags of wordpiece_chars(); pgt_tok_wordpiece uses the same numbers
WP_SPACE, WP_DROP, WP_PAD, WP_PUNCT, WP_BARRIER = 1, 2, 4, 8, 16

# flags of grapheme_classes(); pgt_tok_spm uses the same numbers
G_JOINS, G_EXTEND, G_INCB_EXTEND, G_LINKER, G_CONSONANT, G_PICTO, G_PREPEND, \
    G_CONTROL = 1, 2, 4, 8, 16, 32, 64, 128
G_HANGUL_SHIFT = 8  # L=1 V=2 T=3 LV=4 LVT=5, stored as class << 8


def ranges(values):
    """{code point: flags} -> [first, last, flags, first, last, flags, ...]"""
    out = []
    for c in sorted(values):
        f = values[c]
        if not f:
            continue
        if out and out[-2] == c - 1 and out[-1] == f:
            out[-2] = c
        else:
            out += [c, c, f]
    return out


def _each(normalize, strings, sep="|"):
    """normalize() applied to every string, many per call. sep must be a
    character that normalize() leaves alone and that separates contexts."""
    out = []
    for i in range(0, len(strings), _BATCH):
        part = strings[i:i + _BATCH]
        got = normalize(sep.join(part)).split(sep)
        if len(got) != len(part):  # a string contained sep; go one by one
            got = [normalize(s) for s in part]
        out += got
    return out


# ---------------------------------------------------------------- WordPiece

def wordpiece_chars(clean_text, handle_chinese_chars, strip_accents, lowercase):
    """What BertNormalizer (with these options) and BertPreTokenizer do to each
    character, as {"flags": ranges, "map": {cp: text}, "order": {cp: rank}}.

    WP_DROP     removed before anything else happens
    WP_SPACE    splits words
    WP_PAD      gets a space on both sides (CJK)
    WP_PUNCT    is a word of its own (looked up on the mapped text)
    WP_BARRIER  accent that is removed, but marks do not reorder across it
    map         replacement text when it is not the character itself
    order       marks that survive accent stripping, with their canonical order

    Hangul syllables are not in the map: they decompose by arithmetic, and
    "hangul" says whether they do."""
    from tokenizers import normalizers
    from tokenizers.pre_tokenizers import BertPreTokenizer

    def bert(**on):
        opts = dict(clean_text=False, handle_chinese_chars=False,
                    strip_accents=False, lowercase=False)
        return normalizers.BertNormalizer(**{**opts, **on}).normalize_str

    chars = [chr(c) for c in CODE_POINTS]
    flags = dict.fromkeys(CODE_POINTS, 0)

    if clean_text:
        for c, ch, got in zip(CODE_POINTS, chars, _each(bert(clean_text=True), chars)):
            if got == "":
                flags[c] |= WP_DROP
            elif got != ch and got != " ":
                raise SystemExit(f"clean_text maps U+{c:04X} to {got!r}; not supported")
    if handle_chinese_chars:
        for c, ch, got in zip(CODE_POINTS, chars, _each(bert(handle_chinese_chars=True), chars)):
            if got == f" {ch} ":
                flags[c] |= WP_PAD
            elif got != ch:
                raise SystemExit(f"handle_chinese_chars maps U+{c:04X} to {got!r}; not supported")

    # words: "a?b" stays whole, loses the character (space) or gives three parts
    split = BertPreTokenizer().pre_tokenize_str
    for i in range(0, len(chars), _BATCH):
        got = iter([w for w, _ in split(" ".join(f"a{ch}b" for ch in chars[i:i + _BATCH]))])
        for c, ch in zip(CODE_POINTS[i:i + _BATCH], chars[i:i + _BATCH]):
            w = next(got)
            if w == "a":
                w = next(got)
                if w == ch:
                    flags[c] |= WP_PUNCT
                    w = next(got)
                elif not flags[c] & WP_DROP:
                    flags[c] |= WP_SPACE
                assert w == "b", (hex(c), w)
            else:
                assert w == f"a{ch}b", (hex(c), w)

    text, order, hangul = {}, {}, False
    if strip_accents:
        stripped = dict(zip(CODE_POINTS, _each(bert(strip_accents=True), chars)))
        nfd = normalizers.NFD().normalize_str
        rank = _mark_order(nfd, stripped)
        # survivors need their rank; removed marks without one stop reordering.
        # Seven marks decompose (U+0344), so ask about what they become
        order = {c: r for c, r in rank.items() if stripped[c]}
        for c, s in stripped.items():
            if s == "" and not flags[c] & WP_DROP and any(ord(x) not in rank for x in nfd(chr(c))):
                flags[c] |= WP_BARRIER
        hangul = all(stripped[c] == _jamo(c) for c in range(0xAC00, 0xD7A4))
        if not hangul:
            raise SystemExit("Hangul syllables do not decompose as expected; not supported")
    else:
        stripped = dict(zip(CODE_POINTS, chars))
    lower = dict(zip(CODE_POINTS, chars))
    if lowercase:
        lower = dict(zip(CODE_POINTS, _each(normalizers.Lowercase().normalize_str, chars)))
    for c, ch in zip(CODE_POINTS, chars):
        if flags[c] & WP_DROP or (hangul and 0xAC00 <= c <= 0xD7A3):
            continue
        t = "".join(lower[ord(x)] for x in stripped[c])
        if t != ch:
            text[str(c)] = t
        if len(order) and any(ord(x) in order and lower[ord(x)] != x for x in stripped[c]):
            raise SystemExit(f"U+{c:04X}: a surviving mark changes when lowercased; not supported")
    return {"flags": ranges(flags), "map": text, "hangul": hangul,
            "order": {str(c): r for c, r in order.items()}}


def _jamo(c):
    i = c - 0xAC00
    t = i % 28
    return (chr(0x1100 + i // 588) + chr(0x1161 + i % 588 // 28)
            + (chr(0x11A7 + t) if t else ""))


def _mark_order(nfd, stripped):
    """Canonical combining order of every mark, as the library's NFD sees it:
    {cp: rank}; a character that never moves is left out. Ranks compare like
    combining classes but are not the class numbers."""
    # one well-known mark per combining class, to measure the others against
    refs = {}
    for c in range(0x300, 0x3100):
        k = unicodedata.combining(chr(c))
        if k and k not in refs and nfd("a" + chr(c)) == "a" + chr(c):
            refs[k] = chr(c)
    ks = sorted(refs)
    lo, hi = refs[ks[0]], refs[ks[-1]]
    cand = [c for c in CODE_POINTS if stripped[c] in ("", chr(c))]
    # it moves before a mark of the highest class or lets the lowest pass it
    a = _each(nfd, ["a" + hi + chr(c) for c in cand])
    b = _each(nfd, ["a" + chr(c) + lo for c in cand])
    moving = [c for c, x, y in zip(cand, a, b)
              if x == "a" + chr(c) + hi or y == "a" + lo + chr(c)]
    rank = dict.fromkeys(moving, 0)
    for k in ks:
        r = refs[k]
        for c, x, y in zip(moving, _each(nfd, ["a" + r + chr(c) for c in moving]),
                           _each(nfd, ["a" + chr(c) + r for c in moving])):
            before = x == "a" + chr(c) + r and chr(c) != r   # class below k
            after = y == "a" + r + chr(c) and chr(c) != r    # class above k
            rank[c] += 2 if after else 0 if before else 1
    return rank


# ------------------------------------------------- Precompiled (sentencepiece)

def charsmap_entries(charsmap):
    """All replacements in a precompiled_charsmap that can ever apply, as
    {text: replacement}. The format is a little-endian u32 trie size, a double
    array trie over UTF-8 bytes, then NUL-terminated replacement strings.

    The library uses the SHORTEST entry that starts a cluster and looks up
    clusters of at most 5 bytes, so longer keys and keys that begin with
    another key are never used and are left out."""
    size, = struct.unpack_from("<I", charsmap)
    trie = struct.unpack_from(f"<{size // 4}I", charsmap, 4)
    blob = charsmap[4 + size:]

    def offset(u):
        return (u >> 10) << ((u & (1 << 9)) >> 6)

    out = {}
    stack = [(offset(trie[0]), b"")]
    while stack:
        pos, key = stack.pop()
        for b in range(1, 256):
            p = pos ^ b
            if p >= len(trie) or trie[p] & 0x800000FF != b:
                continue
            child = p ^ offset(trie[p])
            if trie[p] >> 8 & 1:
                start = trie[child] & 0x7FFFFFFF
                out[key + bytes([b])] = blob[start:blob.index(b"\0", start)]
            elif len(key) < 4:
                stack.append((child, key + bytes([b])))
    return {k.decode(): v.decode() for k, v in out.items()}


def _cluster_counter():
    """A function that tells how the library cut strings into clusters.

    It is a Precompiled normalizer with a table of our own: every byte is an
    entry, so a cluster of up to 5 bytes becomes one "X" and the characters of
    a longer cluster become one "X" each. Newline becomes the separator."""
    from tokenizers.normalizers import Precompiled
    units = [0] * 1024
    units[0] = 256 << 10
    for b in range(1, 256):
        leaf = 513 if b == 0x0A else 512
        units[256 ^ b] = b | 1 << 8 | ((256 ^ b) ^ leaf) << 10
    units[512], units[513] = 1 << 31, 1 << 31 | 2
    n = Precompiled(struct.pack("<I1024I", 4096, *units) + b"X\0|\0").normalize_str

    def count(strings):
        out = []
        for i in range(0, len(strings), _BATCH):
            part = strings[i:i + _BATCH]
            got = n("\n".join(part)).split("|")
            assert len(got) == len(part)
            out += map(len, got)
        return out
    return count


def grapheme_classes():
    """The grapheme cluster properties the library uses, measured with
    _cluster_counter(). Returns {"flags": ranges, "linker_alone": bool}.

    linker_alone: Unicode 18 joins a consonant after any linker (rule GB9c);
    earlier versions also want a consonant before the linker.

    Properties that cannot change a replacement are not measured. Regional
    indicators are the main case: they take 4 bytes, so with anything attached
    they are over the 5 byte limit, and alone they are looked up as they are."""
    count = _cluster_counter()
    cps = [c for c in CODE_POINTS if c not in (0x0A, 0x0D)]
    grave, acute, zwj, copy = "\u0300", "\u0301", "\u200d", "\u00a9"
    ka, virama = "\u0915", "\u094d"
    jl, jv, jt = "\u1100", "\u1161", "\u11a8"

    def joined(fmt, n):
        return [x == n for x in count([fmt(chr(c)) for c in cps])]

    linker_alone = count(["a" + virama + ka + grave])[0] == 4
    joins = joined(lambda c: "a" + c, 1)
    prepend = joined(lambda c: c + "a", 1)
    control = joined(lambda c: c + grave + acute, 2)
    extend = joined(lambda c: copy + c + zwj + copy + grave, 5)
    picto = joined(lambda c: c + zwj + copy + grave, 4)
    incb_ext = joined(lambda c: ka + virama + c + ka + grave, 5)
    linker = joined(lambda c: ka + c + grave + ka + grave, 5)
    cons_after = joined(lambda c: ka + virama + c + grave, 4)
    cons_before = joined(lambda c: c + virama + ka + grave, 4)
    before_v = joined(lambda c: c + jv + grave, 3)
    before_t = joined(lambda c: c + jt + grave, 3)
    after_l = joined(lambda c: jl + c + grave, 3)
    after_v = joined(lambda c: jv + c + grave, 3)

    flags = {0x0A: G_CONTROL, 0x0D: G_CONTROL}
    for i, c in enumerate(cps):
        f = 0
        if joins[i]:
            f |= G_JOINS | (G_EXTEND if extend[i] else 0) | (G_INCB_EXTEND if incb_ext[i] else 0)
        elif control[i]:
            f |= G_CONTROL
        elif prepend[i]:
            f |= G_PREPEND
        else:
            if picto[i]:
                f |= G_PICTO
            # a 4 byte consonant shows only as the one before the linker
            if (cons_after[i] and c < 0x10000) or (cons_before[i] and not linker_alone):
                f |= G_CONSONANT
            if before_v[i]:
                h = 1 if not before_t[i] else 2 if after_v[i] else 4
            else:
                h = 0 if not before_t[i] else 5 if after_l[i] else 3
            f |= h << G_HANGUL_SHIFT
        if linker[i]:
            f |= G_LINKER
        flags[c] = f
    return {"flags": ranges(flags), "linker_alone": linker_alone}


def whitespace():
    """The characters WhitespaceSplit splits on."""
    from tokenizers.pre_tokenizers import WhitespaceSplit
    split = WhitespaceSplit().pre_tokenize_str
    out = []
    for i in range(0, len(CODE_POINTS), _BATCH):
        part = CODE_POINTS[i:i + _BATCH]
        text = "".join(f"a{chr(c)}" for c in part)
        if len(split(text)) > 1:
            out += [c for c in part if len(split(f"a{chr(c)}b")) == 2]
    return out
