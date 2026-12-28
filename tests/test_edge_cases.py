"""Token ids in the database must equal the HuggingFace fast tokenizer's.

The installed transformers + tokenizers are the ground truth. Two sets:

  quick (default)      known hard texts, all punctuation, marks, controls and
                       spaces, special tokens, long words, truncation, a seeded
                       sample of random strings. A few seconds per model.
  PGT_FULL_SWEEP=1     adds every code point, every assigned one in more
                       contexts, base + marks, Hangul jamo, emoji sequences,
                       every vocabulary piece, 100k random strings. Split into
                       independent parts: run it with pytest-xdist, -n 5.

Models:
  PGT_MODELS=a,b          test these, and fail when one is not exported and
                          loaded. Unset: every exported model of the registry.
  PGT_TOKENIZER_ONLY=c,d  test the tokenizers of these without their weights.
                          Nothing is stored in the database. "c+chars" is
                          the tokenizer of c with a vocabulary of our own: one
                          piece per character. In a real vocabulary most
                          characters are unknown, and two different wrong
                          texts both give the unknown id; here they do not.
"""
import hashlib
import itertools
import json
import os
import random
import sys
import time
import unicodedata

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pg_transformers import maps, registry, tokenizer_data

FULL = os.environ.get("PGT_FULL_SWEEP") == "1"
_names = lambda var: [k for k in os.environ.get(var, "").split(",") if k]
NAMED, ONLY = _names("PGT_MODELS"), _names("PGT_TOKENIZER_ONLY")
KEYS = (NAMED or ([] if ONLY else list(registry.load_registry()))) + ONLY


# ------------------------------------------------------------------- texts

SENTENCES = [
    "Ação rescisória nº 5 – “art. 7º” … R$ 10,00", "L'été dernier, à Orléans, où çà ? Là-bas !",
    "Договор аренды № 5 — «срок» истёк, ёлка и йод", "Η σύμβαση είναι άκυρη; Ναι. ΟΔΟΣ ΣΟΦΟΣ",
    "العقد باطل، هل توافق؟ الْعَقْدُ بَاطِلٌ", "החוזה בטל ומבוטל, שָׁלוֹם־עֲלֵיכֶם",
    "अनुबंध शून्य है। क्या आप सहमत हैं? क़ानून ज़रूर", "চুক্তি বাতিল। আপনি কি একমত? ড়য়ঢ়",
    "ஒப்பந்தம் செல்லாது. கொடுத்தோம்", "ഉടമ്പടി അസാധുവാണ്. ന്‍ ക്ഷ", "గడువు ముగిసింది, క్షమించండి",
    "สัญญาเป็นโมฆะ น้ำใจที่กรุงเทพฯ", "ສັນຍາເປັນໂມຄະ ນ້ຳ", "စာချုပ်သည် ပျက်ပြယ်သည်။ မြန်မာ",
    "កិច្ចសន្យាទុកជាមោឃៈ។ ស្ត្រី", "གྲོས་མཐུན་རྩིས་མེད། བོད་སྐད།", "ხელშეკრულება ბათილია ᲐᲑᲒ",
    "Պայմանագիրն անվավեր է։ Այո՛, և", "ውሉ ዋጋ የለውም። እሺ፣ ደህና", "契約は無効です。〒100「東京」が、ぱぴぷ", "ｶﾞｷﾞ ﾊﾟﾋﾟ ㌔ ㍻ ㈱",
    "合同无效，请确认。臺灣《民法》", "계약은 무효입니다. 각하 값 뷁", "Hợp đồng vô hiệu, điều khoản số 7, ườ ỡ ậ",
    "İstanbul sözleşmesi geçersizdir, ILIK ışık", "Der Vertrag ist ungültig – § 134 BGB, STRASSE ẞß",
    "Umowa jest nieważna, zażółć gęślą jaźń", "Smlouva je neplatná: příliš žluťoučký kůň",
    "ʻŌlelo Hawaiʻi, Yorùbá ọ̀rọ̀ ẹ̀kọ́, Ɗan Hausa", "x² + y³ = H₂O (1⁄2) 10⁻³ ≠ ∑∫ ﬀ ﬃ Å K Ω",
    "um\u2028dois\u2029três\u0085quatro\u000bcinco\u000cseis\rsete\r\noito", "［注］｛１｝ＡＢＣ　ｘ",
    "ok 👍🏽 ❤️ 👨‍👩‍👧 1️⃣ #️⃣ 🏴󠁧󠁢󠁥󠁮󠁧󠁿 🇧🇷🇵🇹🇧 ©️ ©‍© ™️",
]

TEXTS = SENTENCES + [
    "", "   ", "\t\n  \t", "a", " palavra ", "\u3000", "\u200b", "\u0301", " \u0301 ", "\u2581", "\ufeff",
    "café naïve déjà-vu à propos", "AÇÃO RESCISÓRIA Nº 12.345/SP",
    "art. 483, §2º, da CLT c/c art. 5º, XXXV, CF/88",
    "L'exception d'inexécution (art. 1219 du Code civil français)",
    "The plaintiff's motion was denied.", "half ½ ligature ﬁle ﬂow №5 Ⅷ",
    "ｆｕｌｌｗｉｄｔｈ　ｔｅｘｔ１２３", "①②③ ㊙ ㍿", "emoji 😀 no meio 🇧🇷 do texto",
    "中文法律文件 混合 português 텍스트", "日本語のテキストです",
    "hífen-composto auto-aplicável ex-empregado", "R$ 1.234.567,89 (um milhão)",
    "e-mail: foo.bar@example.com.br; url: https://ex.com/a?b=1&c=2",
    "quotes “curly” and ‘single’ and «guillemets»", "dash — em, – en, − minus",
    "astral \U0001D4D2\U0001D4EA math script", "zero\u200bwidth\u200bspace and\u00a0nbsp",
    "narrow nbsp: 1\u202f234,56\u00a0€ (French)", "soft\u00adhyphen inside",
    "bidi \u202amarks\u202c and word\u2060joiner", "control\x01chars\x02here",
    "Ação:rescisão(art.483,CLT).Sem espaços!", "MAIÚSCULAS ACENTUADAS: ÁÉÍÓÚ ÂÊÔ ÃÕ Ç",
    # the space marker of sentencepiece written in the text
    "a\u2581b", "\u2581\u2581a", "a \u2581 b", "\u2581", "a\u2581\u2581", "\u2581\u0301a",
    # accents that survive accent stripping are put in canonical order
    "a\U0001d165\U0001d16db", "a\u302e\u302ab", "a\u0301\u0323\u302eb", "x\u0f39\u0f72\u0f71y",
    "a\u302e\U0001d165b", "a\u302e\u0941\U0001d165b", "a\u302e\u0301\U0001d165b", "a\u302e\u200b\U0001d165b",
    # a mark that is stripped but decomposes does not stop the reordering
    "\u302e\u0344\U0001d165", "\u302f\u0f73\U0001d165",
    # clusters: a short one is replaced whole, a long one character by character
    # joined only under the rules of Unicode 18, which the library does not have yet
    "\u00bd\u094d\U00011b0a", "\u00bd\u094d\U00011103",
    "\u0958\u0300", "\u0915\u094d\u0958\u0300", "\u00bd\u0301", "\u00bd\u0301\u0301\u0301", "ﬁ\u0301", "\r\n",
    "\u0600a", "\u0600\u00bd", "\u1100\u1161\u11a8\u11a8", "\uac00\u11a8", "\u00a9\u200d\u00ae\u0300", "\u2122\u0308",
    "\u00a9\u200d\u2122\u0300", "a\u200d\u2122\u0300", "\u00a9\u0301\u200d\u2122\u0300", "\u00a9\u200d\u200d\u2122\u0300",
    "a\u094d\u0958\u0300", "\u0915\u094d\u200d\u0958\u0300", "\u0915\u094d\u200c\u0958\u0300", "\u0915\u0300\u0958\u0300",
    # names that a careless lookup table would find in every object
    "constructor __proto__ hasOwnProperty toString",
]


def is_assigned(c):
    return unicodedata.category(chr(c)) not in ("Cn", "Cs", "Co")


ASSIGNED = [c for c in maps.CODE_POINTS if is_assigned(c)]
MARKS = [c for c in ASSIGNED if unicodedata.category(chr(c))[0] == "M"]


def special_texts(tok):
    """Special tokens written in the text, alone and against other text."""
    out = []
    names = list(tok.all_special_tokens)
    for t in names:
        for f in ("{}", "a{}b", "a {} b", "a  {}  b", "\t{}\n", "{0}{0}", "é{}\u0301", "\u0600{}", "a\u00a0{}\u2003b",
                  "\u2581{}\u2581", "x{} ", " {}x"):
            out.append(f.format(t))
        out += [t.lower(), t.upper(), t[:-1], t[1:], t[:2] + t, t + t[1:],
                "".join(chr(ord(c) + 0xFEE0) for c in t)]   # full-width: becomes the piece after NFKC
    out += [a + b for a in names for b in names] + [" ".join(names)]
    return out


def long_texts(maxn):
    out = []
    for unit in ("x", "é", "e\u0301", "\U0001D4D2", "中", "가", "\u200b", "ก", "1", "\u302e"):
        out += [unit * n for n in (49, 50, 51, 99, 100, 101, 102, 200, 201)]
        out.append("word" + unit * 120 + "end")
    out.append("supercalifragilisticexpialidocious" * 4)
    for unit in ("a ", "casa ", "ação, ", "xqzv ", "日", "[SEP]", "<s>", "<mask> ", "\U0001F600"):
        out += [unit * n for n in range(maxn - 4, maxn + 3)]
        out += ["b " * k + unit * 3 for k in range(maxn - 6, maxn)]
    out.append(" ".join(SENTENCES * 4))
    return out


def mark_texts(rng, n):
    """Base + one to three marks."""
    bases = "aeiouAEIOUcnyıßøđ\u00bd\u00a8\u1fbd\u0915\u0958\u0e01\u05d0\u0627\u0985\u0b95\u1100\uac00\u3042\u30ab中\U00011013\U0001F600 1.\u2581"
    common = [c for c in MARKS if c < 0x370]
    return ["".join([rng.choice(bases)] + [chr(rng.choice(common if rng.random() < .5 else MARKS))
                                           for _ in range(rng.randint(1, 3))]) + rng.choice(["", "b", " b"])
            for _ in range(n)]


def jamo_texts(rng, n):
    pool = ([chr(c) for c in range(0x1100, 0x1200)] + [chr(c) for c in range(0xA960, 0xA97D)]
            + [chr(c) for c in range(0xD7B0, 0xD7FC)] + ["\u0300", "\u302e", " ", "a"]
            + [chr(c) for c in range(0x3131, 0x318F)] + [chr(c) for c in range(0xFFA1, 0xFFDD)]
            + [chr(rng.randint(0xAC00, 0xD7A3)) for _ in range(300)])
    return ["".join(rng.choices(pool, k=rng.randint(1, 6))) for _ in range(n)]


def emoji_texts(rng, n):
    pict = [c for c in ASSIGNED if 0x1F300 <= c <= 0x1FAFF or 0x2600 <= c <= 0x27BF] + [0xA9, 0xAE, 0x2122, 0x203C]
    glue = ["\u200d"] * 6 + ["\ufe0f"] * 3 + ["\u20e3", "\U0001F3FD", "\u0301", " ", "a", "1", "#",
                                              "\U000E0067", "\U000E007F"]
    ri = [chr(c) for c in range(0x1F1E6, 0x1F200)]
    return ["".join(rng.choice(ri) if rng.random() < .2 else chr(rng.choice(pict)) if rng.random() < .6
                    else rng.choice(glue) for _ in range(rng.randint(1, 8))) for _ in range(n)]


def random_texts(rng, n, tok):
    """Strings mixed from scripts, marks, controls, spaces and special tokens."""
    words = " ".join(SENTENCES).split()
    words += [unicodedata.normalize("NFD", w) for w in words]
    odd = [chr(c) for c in ASSIGNED if unicodedata.category(chr(c)) in ("Cc", "Cf", "Zs", "Zl", "Zp", "Me", "Nl", "No", "Lm")]
    pools = [lambda: rng.choice(words), lambda: rng.choice(" \t\n\u00a0\u3000\u2028"), lambda: " ",
             lambda: chr(rng.choice(ASSIGNED)), lambda: chr(rng.choice(MARKS)), lambda: rng.choice(odd),
             lambda: chr(rng.randint(0x20, 0x24F)), lambda: chr(rng.randint(0x300, 0x1FFF)),
             lambda: rng.choice(tok.all_special_tokens), lambda: rng.choice("\u200d\u094d\u0600\u2581\ufffd\ufeff"),
             lambda: chr(rng.choice(maps.CODE_POINTS))]
    return ["".join(rng.choice(pools)() for _ in range(rng.randint(1, 25))) for _ in range(n)]


# ----------------------------------------------------------------- compare

class CharacterTokenizer:
    """A real tokenizer with one piece per character, special tokens unchanged."""
    is_fast, truncation_side = True, "right"

    def __init__(self, tok):
        from tokenizers import Tokenizer
        b = json.loads(tok.backend_tokenizer.to_str())
        m, self.all_special_tokens = b["model"], tok.all_special_tokens
        taken = {t["id"]: t["content"] for t in b["added_tokens"]}
        wp = m["type"] == "WordPiece"
        chars = [chr(c) for c in ASSIGNED]
        if wp:
            chars += [m["continuing_subword_prefix"] + c for c in chars]
        chars += [f"unused{i}" for i in range(max(taken))]   # special tokens keep their high ids
        fill = iter(chars)
        pieces = [taken.get(i) or next(fill) for i in range(len(chars))]
        m["vocab"] = {p: i for i, p in enumerate(pieces)} if wp else \
            [[p, 0.0 if i in taken else -1.0 - i % 7] for i, p in enumerate(pieces)]
        self.backend_tokenizer = Tokenizer.from_str(json.dumps(b))

    def get_vocab(self):
        return self.backend_tokenizer.get_vocab()


class Model:
    def __init__(self, key):
        import psycopg
        from transformers import AutoTokenizer
        path = os.path.join(registry.artifacts_dir(), f"{key}_meta.json")
        only = key in ONLY
        if not only and not os.path.exists(path):
            if key in NAMED:
                pytest.fail(f"PGT_MODELS names {key}, but it is not exported")
            pytest.skip(f"no artifacts for {key}; run export+load first")
        m = registry.model(key.removesuffix("+chars"))
        meta = {"maxn": m["max_tokens"], "hf_id": m["hf_id"], "revision": m.get("revision")} if only else json.load(open(path))
        self.key, self.maxn = key, meta["maxn"]
        self.tok = AutoTokenizer.from_pretrained(meta["hf_id"], revision=meta.get("revision"))
        if key.endswith("+chars"):
            self.tok = CharacterTokenizer(self.tok)
        self.fast = self.tok.backend_tokenizer
        self.conn = psycopg.connect(registry.default_dsn(), autocommit=True)
        self.cur = self.conn.cursor()
        if only:
            self._tokenizer_only(m)
        else:
            self.cur.execute("select pgt_load(%s)", (key,))

    def _tokenizer_only(self, m):
        """Parse the tokenizer data in this session as pgt_load would, with no
        kernel behind it. The rows are rolled back."""
        import tokenizers
        code = b"".join(open(x.__file__, "rb").read() for x in (maps, tokenizer_data))
        tag = hashlib.sha256(code + self.fast.to_str().encode()).hexdigest()[:12]
        cache = os.path.join(registry.artifacts_dir(), f"tokenizer-only-{tokenizers.__version__}-{tag}.json")
        if not os.path.exists(cache):
            rows = {k: tokenizer_data.dump(d) for k, d in tokenizer_data.rows(self.tok, m["tokenizer"]).items()}
            with open(f"{cache}.{os.getpid()}", "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False)
            os.replace(f.name, cache)
        rows = json.load(open(cache, encoding="utf-8"))
        with self.conn.transaction(force_rollback=True):
            self.cur.execute("delete from pgt_vocab where key=%s", (self.key,))
            for kind, data in rows.items():
                self.cur.execute("insert into pgt_vocab values (%s,%s,%s)", (self.key, kind, data))
            self.cur.execute("""create function pg_temp.pgt_test_put(k text, maxn int) returns text language plv8 as $$
                var p = plv8.find_function('pgt_parse_vocab')(k);
                globalThis.__pgt2 = globalThis.__pgt2 || {};
                globalThis.__pgt2[k] = { ex: null, meta: { maxn: maxn }, vocab: p.vocab, kind: p.kind, flavor: '' };
                return p.kind; $$""")
            self.cur.execute("select pg_temp.pgt_test_put(%s,%s)", (self.key, self.maxn))

    def hf(self, texts):
        """What tok(text, truncation=True, max_length=maxn) gives, as SQL arrays."""
        self.fast.no_padding()
        self.fast.enable_truncation(self.maxn)
        return ["{" + ",".join(map(str, e.ids)) + "}" for e in self.fast.encode_batch_fast(texts)]

    def db(self, texts):
        self.cur.execute("select pgt_tokenize(%s, t)::text from unnest(%s::text[]) with ordinality u(t, o) "
                         "order by o", (self.key, texts))
        return [r[0] for r in self.cur.fetchall()]

    def check(self, texts, batch=20_000):
        texts = iter(texts)
        n, bad = 0, []
        while part := list(itertools.islice(texts, batch)):
            n += len(part)
            bad += [(t, h, d) for t, h, d in zip(part, self.hf(part), self.db(part), strict=True) if h != d]
        assert n
        print(f"{self.key}: {n - len(bad)}/{n} equal")
        import tokenizers
        assert not bad, (f"{self.key}: {len(bad)} of {n} texts differ from tokenizers {tokenizers.__version__}:\n"
                         + "\n".join(f"  {ascii(t[:60])}\n    HF {h[:120]}\n    DB {d[:120]}" for t, h, d in bad[:15]))


@pytest.fixture(scope="module")
def model(request):
    m = Model(request.param)
    yield m
    m.conn.close()


each_model = pytest.mark.parametrize("model", KEYS, indirect=True, scope="module")
full_sweep = pytest.mark.skipif(not FULL, reason="set PGT_FULL_SWEEP=1")


# ------------------------------------------------------------------- quick

@each_model
def test_edge_cases(model):
    texts = [f(t) for t in TEXTS for f in (str, lambda t: unicodedata.normalize("NFC", t),
                                           lambda t: unicodedata.normalize("NFD", t),
                                           lambda t: unicodedata.normalize("NFKD", t), str.upper, str.lower)]
    texts += special_texts(model.tok) + long_texts(model.maxn)
    # the shortcut used for speed must give what users get
    if callable(model.tok):
        assert model.hf(TEXTS) == ["{" + ",".join(map(str, x)) + "}" for x in
                                   model.tok(TEXTS, truncation=True, max_length=model.maxn)["input_ids"]]
    model.check(texts)


@each_model
def test_quick_characters(model):
    """All punctuation, marks, controls, spaces and symbols, and a sample of the rest."""
    cps = [c for c in ASSIGNED if unicodedata.category(chr(c))[0] in "PMCZ"]
    cps += random.Random(1).sample(maps.CODE_POINTS, 5000)
    cps += range(0x1AB0, 0x1B00)   # marks that new Unicode versions keep adding to
    model.check(f(chr(c)) for c in cps for f in ("a{}b".format, "{}\u0301 x".format, "\u00bd{}".format))
    # every mark between two that survive accent stripping and are out of order
    model.check(f"\u302e{chr(c)}\U0001d165b" for c in MARKS)


@each_model
def test_quick_random(model):
    rng = random.Random(2)
    model.check(mark_texts(rng, 3000) + jamo_texts(rng, 1000) + emoji_texts(rng, 1000)
                + random_texts(rng, 3000, model.tok))


@each_model
def test_long_run_of_marks(model):
    """Time must grow with the length, not with its square: this text took
    seconds on plv8 3.2 when each mark was inserted in place."""
    text = "a" + "\u302e\U0001d165" * 40_000
    model.check([text])
    t0 = time.monotonic()
    model.db([text])
    assert time.monotonic() - t0 < 2


@each_model
def test_old_data_is_refused(model):
    import psycopg
    for data in ('{"vocab": {}}', '{"format": 1}', '{"format": 3}'):
        with pytest.raises(psycopg.Error, match="format 2; export and load it again"):
            with model.conn.transaction(force_rollback=True):
                model.cur.execute("delete from pgt_vocab where key=%s", (model.key,))
                model.cur.execute("insert into pgt_vocab values (%s,'wordpiece',%s)", (model.key, data))
                model.cur.execute("select pgt_parse_vocab(%s)", (model.key,))
    with pytest.raises(psycopg.Error, match="no tokenizer data"):
        model.cur.execute("select pgt_parse_vocab('no such model')")


@pytest.mark.parametrize("path,value", [
    (("normalizer",), {"type": "Lowercase"}), (("normalizer", "new_option"), True),
    (("pre_tokenizer",), {"type": "Whitespace"}), (("model", "type"), "BPE"), (("model", "dropout"), 0.1),
    (("post_processor",), None), (("added_tokens", 0, "single_word"), True), (("added_tokens", 0, "normalized"), True),
], ids=lambda x: "-".join(map(str, x)) if isinstance(x, tuple) else "")
def test_unsupported_configuration_is_refused(path, value):
    """Offline: a tokenizer the SQL does not implement must not be exported."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    t = Tokenizer(models.WordPiece({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3}, unk_token="[UNK]"))
    t.normalizer, t.pre_tokenizer = normalizers.BertNormalizer(), pre_tokenizers.BertPreTokenizer()
    t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    t.add_special_tokens(["[SEP]"])
    b = json.loads(t.to_str())
    d = b
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value

    class Fake:
        is_fast, truncation_side = True, "right"

        class backend_tokenizer:
            to_str = staticmethod(lambda: json.dumps(b))
    with pytest.raises(tokenizer_data.Unsupported, match="unsupported tokenizer"):
        tokenizer_data.rows(Fake, "wordpiece")


# -------------------------------------------------------------- full sweep

@full_sweep
@pytest.mark.parametrize("part", range(4))
@each_model
def test_sweep_every_code_point(model, part):
    """Also the unassigned and private ones: they are text PostgreSQL accepts.
    After "\u00bd", which the spm models rewrite, a character that joins it is
    dropped. Which ones join depends on the Unicode version of the library."""
    size = len(maps.CODE_POINTS) // 4 + 1
    model.check(f"a{chr(c)}b \u00bd{chr(c)}" for c in maps.CODE_POINTS[part * size:(part + 1) * size])


@full_sweep
@pytest.mark.parametrize("context", [
    "{0}", "{0}a", "a {0} b", "{0}{0}", "É{0}\u0301x", "{0}\u0327\u0301", "\uac00{0}\u11a8", "\u0915\u094d{0}\u0300",
    "\u00a9{0}\u200d\u00a9\u0300", "\u0e01{0}1",
], ids=lambda c: ascii(c).strip("'").replace("\\", ""))
@each_model
def test_sweep_assigned(model, context):
    model.check(context.format(chr(c)) for c in ASSIGNED)


@full_sweep
@pytest.mark.parametrize("base", ["e", "\u00bd", "\u0915", "\U00011013"], ids=ascii)
@each_model
def test_sweep_mark_pairs(model, base):
    """Every mark with every other of a set that has all combining classes."""
    seen = {}
    for c in MARKS:
        seen.setdefault((unicodedata.combining(chr(c)), unicodedata.category(chr(c))), c)
    model.check(base + x + y + "b" for c in MARKS for k in seen.values()
                for x, y in ((chr(c), chr(k)), (chr(k), chr(c))))


@full_sweep
@each_model
def test_sweep_sequences(model):
    rng = random.Random(3)
    model.check(mark_texts(rng, 100_000) + jamo_texts(rng, 50_000) + emoji_texts(rng, 50_000))


@full_sweep
@pytest.mark.parametrize("seed", range(4))
@each_model
def test_sweep_random(model, seed):
    model.check(random_texts(random.Random(100 + seed), 25_000, model.tok))


@full_sweep
@each_model
def test_sweep_vocabulary(model):
    """Every vocabulary piece as text, and pairs of pieces run together."""
    pieces = sorted(model.tok.get_vocab())
    rng = random.Random(4)
    model.check(itertools.chain(pieces, (rng.choice(pieces) + rng.choice(pieces).lstrip("\u2581#")
                                         for _ in range(100_000))))
