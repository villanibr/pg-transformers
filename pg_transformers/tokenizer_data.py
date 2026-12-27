"""Turn a HuggingFace fast tokenizer into the data the plv8 tokenizers read.

Everything comes from the instantiated tokenizer's backend JSON (vocabulary,
scores, normalizer, pre-tokenizer, added tokens) and from the installed
tokenizers library itself (see maps.py). A configuration the SQL port does not
implement is refused here, so it can never give wrong ids later.

rows() returns {kind: data} for the pgt_vocab table:
  wordpiece  {format, pieces, cls, sep, unk, prefix, max_chars, added, space, chars}
  spm        {format, pieces, scores, unk_id, cls_id, sep_id, added}
  nfkc       {format, map, graphemes, space}
"""
import base64
import functools
import json

from . import maps

FORMAT = 2  # pgt_parse_vocab in sql/pg_transformers.sql accepts only this one


class Unsupported(SystemExit):
    pass


def _want(what, got, expected):
    if got != expected:
        import tokenizers
        import transformers
        raise Unsupported(
            f"unsupported tokenizer, {what} is {json.dumps(got)[:300]}; the SQL port "
            f"implements only {json.dumps(expected)[:300]} "
            f"(transformers {transformers.__version__}, tokenizers {tokenizers.__version__})")


def _get(d, *path):
    for p in path:
        d = d.get(p) if isinstance(d, dict) else None
    return d


def rows(tok, kind):
    """tok: a transformers fast tokenizer; kind: 'wordpiece' or 'spm'."""
    if not getattr(tok, "is_fast", False):
        raise Unsupported("the tokenizer has no fast (Rust) backend")
    _want("truncation_side", tok.truncation_side, "right")
    b = json.loads(tok.backend_tokenizer.to_str())
    first, last = _template(b["post_processor"])
    return (_spm if kind == "spm" else _wordpiece)(b, first, last)


def _template(pp):
    """(first id, last id) around a single text."""
    _want("post_processor", _get(pp, "type"), "TemplateProcessing")
    single = pp["single"]
    shape = [next(iter(x)) for x in single]
    _want("the single-text template", shape, ["SpecialToken", "Sequence", "SpecialToken"])
    ids = [pp["special_tokens"][single[i]["SpecialToken"]["id"]]["ids"] for i in (0, 2)]
    _want("the special token ids per side", [len(x) for x in ids], [1, 1])
    return ids[0][0], ids[1][0]


def _added(b):
    """Added tokens are found in the raw text, before normalization."""
    out = []
    for t in b["added_tokens"]:
        _want(f"added token {t['content']!r}",
              {k: t[k] for k in ("single_word", "normalized")},
              {"single_word": False, "normalized": False})
        if not t["content"]:
            raise Unsupported("an added token is empty")
        out.append({k: t[k] for k in ("content", "id", "lstrip", "rstrip")})
    return out


def _wordpiece(b, cls, sep):
    m, n = b["model"], b["normalizer"]
    _want("model", {k: v for k, v in m.items() if k not in
                    ("vocab", "unk_token", "continuing_subword_prefix", "max_input_chars_per_word")},
          {"type": "WordPiece"})
    _want("normalizer", _get(n, "type"), "BertNormalizer")
    _want("normalizer options", sorted(n),
          ["clean_text", "handle_chinese_chars", "lowercase", "strip_accents", "type"])
    _want("pre_tokenizer", b["pre_tokenizer"], {"type": "BertPreTokenizer"})
    pieces = [None] * (max(m["vocab"].values()) + 1)
    for p, i in m["vocab"].items():
        if pieces[i] is not None:
            raise Unsupported(f"vocabulary id {i} is used twice")
        pieces[i] = p
    strip = n["lowercase"] if n["strip_accents"] is None else n["strip_accents"]
    return {"wordpiece": {
        "format": FORMAT, "pieces": pieces, "cls": cls, "sep": sep,
        "unk": m["vocab"][m["unk_token"]], "prefix": m["continuing_subword_prefix"],
        "max_chars": m["max_input_chars_per_word"], "added": _added(b),
        "space": _whitespace(),
        "chars": _wordpiece_chars(n["clean_text"], n["handle_chinese_chars"],
                                  strip, n["lowercase"])}}


def _spm(b, cls, sep):
    m, n = b["model"], b["normalizer"]
    _want("model", {k: v for k, v in m.items() if k not in ("vocab", "unk_id")},
          {"type": "Unigram", "byte_fallback": False})
    _want("normalizer", _get(n, "type"), "Precompiled")
    _want("normalizer options", sorted(n), ["precompiled_charsmap", "type"])
    _want("pre_tokenizer", b["pre_tokenizer"], {"type": "Sequence", "pretokenizers": [
        {"type": "WhitespaceSplit"},
        {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True}]})
    if m["unk_id"] is None:
        raise Unsupported("the Unigram model has no unknown token")
    return {
        "spm": {"format": FORMAT, "pieces": [p for p, _ in m["vocab"]],
                "scores": [s for _, s in m["vocab"]], "unk_id": m["unk_id"],
                "cls_id": cls, "sep_id": sep, "added": _added(b)},
        "nfkc": {"format": FORMAT,
                 "map": maps.charsmap_entries(base64.b64decode(n["precompiled_charsmap"])),
                 "graphemes": _grapheme_classes(), "space": _whitespace()}}


# the same for every model, and slow enough (20 to 50 s) to keep per process
_wordpiece_chars = functools.cache(maps.wordpiece_chars)
_grapheme_classes = functools.cache(maps.grapheme_classes)
_whitespace = functools.cache(maps.whitespace)


def dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
