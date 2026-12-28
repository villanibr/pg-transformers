-- pg-transformers: transformer sentence embeddings inside PostgreSQL.
-- Requires only plv8 (V8 with WebAssembly+SIMD). Multiple models coexist,
-- keyed by name:
--   pgt_model(key, wasm bytea, meta jsonb, wasm_relaxed bytea)
--     wasm_relaxed is the +relaxed-simd kernel build (FMA / int8 dot
--     products); pgt_load picks it when the session's V8 supports the
--     feature (V8 11.4+, e.g. plv8 3.2.x) and falls back to wasm otherwise.
--   pgt_rest(key, idx, chunk bytea)   -- positions+layers, ordered
--   pgt_word(key, idx, chunk bytea)   -- word-embedding table, ordered
--   pgt_vocab(key, kind text, data text)  -- kind: 'wordpiece'|'spm'|'nfkc',
--                                         JSON made by pg_transformers/tokenizer_data.py
-- Load a model into the session with pgt_load(key); embed with pgt_embed(key, text).
--
-- pg_transformers/load.py runs this file inside the transaction that loads the
-- models, so keep it free of statements that lock a table when there is
-- nothing to change: other sessions read these tables until the commit.
--
-- Loaded models are cached per session in globalThis.__pgt2[key]:
--   { ex, meta, vocab, kind, flavor, bytes }
-- Releases before 0.4 used globalThis.__pgt. The new name keeps these
-- functions away from entries the old ones cached in an open session.

CREATE EXTENSION IF NOT EXISTS plv8;

CREATE TABLE IF NOT EXISTS pgt_model (key text PRIMARY KEY, wasm bytea, meta jsonb);
CREATE TABLE IF NOT EXISTS pgt_rest (key text, idx int, chunk bytea, PRIMARY KEY (key, idx));
CREATE TABLE IF NOT EXISTS pgt_word (key text, idx int, chunk bytea, PRIMARY KEY (key, idx));
CREATE TABLE IF NOT EXISTS pgt_vocab (key text, kind text, data text, PRIMARY KEY (key, kind));
-- installs older than 0.3 lack this column. ADD COLUMN IF NOT EXISTS would lock
-- the table even when the column is there, so look first
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = 'pgt_model'::regclass
                 AND attname = 'wasm_relaxed' AND NOT attisdropped) THEN
    ALTER TABLE pgt_model ADD COLUMN wasm_relaxed bytea;
  END IF;
END $$;

-- CREATE OR REPLACE turns SECURITY DEFINER off. Remember which functions had it;
-- the end of this file turns it on again.
DO $$ BEGIN
  PERFORM set_config('pgt.definer', coalesce(string_agg(oid::text, ' '), ''), false)
  FROM pg_proc WHERE prosecdef AND proname LIKE 'pgt\_%'
                 AND pronamespace = quote_ident(current_schema())::regnamespace;
END $$;

-- pre-0.3 installs have a one-argument pgt_load; drop it so the call
-- pgt_load(key) resolves unambiguously to the two-argument form below
DROP FUNCTION IF EXISTS pgt_load(text);

-- Loads a model into this session: weights into wasm memory, tokenizer data
-- into JavaScript objects. Before the model becomes usable it must pass its
-- self-test: the texts in meta.selftest have to give the same token ids as the
-- HuggingFace tokenizer, and an embedding within meta.min_cosine of PyTorch's.
-- Everything it reads must also have the sha256 that the load recorded in
-- meta.sha256, because the texts use only a small part of the weights.
-- Anything else is an error, and a copy that was already loaded stays in use.
-- Calling it again is cheap; it reloads only when the stored model changed
-- (meta.digest) or another flavor is asked for.
CREATE OR REPLACE FUNCTION pgt_load(mkey text, flavor text DEFAULT NULL) RETURNS text LANGUAGE plv8 AS $js$
  var FORMAT = 2, CANCELED = '57014';   // SQLSTATE of a cancel or statement_timeout
  var cache = globalThis.__pgt2 = globalThis.__pgt2 || {};
  if (flavor && flavor !== 'relaxed' && flavor !== 'baseline')
    plv8.elog(ERROR, "unknown flavor '" + flavor + "'; use 'relaxed' or 'baseline'");
  // Three rules for reading the tables here:
  // - Never hand plv8 a stored value as it is. A big one is compressed or kept
  //   out of line, plv8 fetches it while converting it to JavaScript, and a
  //   cancel or statement_timeout during that fetch leaves V8 broken: the next
  //   call in the session crashes the whole server. An expression (chunk || '',
  //   meta::text) makes SQL do the fetching, where a cancel is a plain error.
  // - No cursors: fetch() has the same problem, even with an expression.
  // - Do not return weights from a query. plv8 frees no query result before the
  //   function ends, which for bge-m3 is 2.2GB on top of the wasm memory. SQL
  //   passes the chunks to pgt_load_chunk instead, and frees each one after it.
  function storedVersion() {
    var r = plv8.execute("select xmin::text as version from pgt_model where key=$1", [mkey])[0];
    return r && r.version;
  }

  function readModel(meta) {
    var sums = meta.sha256;
    function check(what, got, want) {
      if (got !== want)
        plv8.elog(ERROR, 'the stored ' + what + " of '" + mkey + "' is damaged: it differs from the sha256 " +
          'recorded when it was loaded; load it again: pg-transformers load ' + mkey);
    }
    var u8 = function (b) { return (b instanceof Uint8Array) ? b : new Uint8Array(b); };
    // does this V8 validate relaxed SIMD? (60-byte probe: f32x4.relaxed_madd)
    var probe = [0x00,0x61,0x73,0x6d,1,0,0,0, 1,4,1,0x60,0,0, 3,2,1,0,
                 0x0a,0x3e,1,0x3c,0,
                 0xfd,0x0c,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                 0xfd,0x0c,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                 0xfd,0x0c,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                 0xfd,0x85,0x02, 0x1a, 0x0b];
    var relaxedOk = WebAssembly.validate(new Uint8Array(probe));
    // On x86 the relaxed int8 dot is a bad deal: V8's optimizing compiler
    // lowers the 3-dot chain slower than the baseline i16 path, and its
    // baseline compiler (which runs the first calls of a session) gets the
    // signed x unsigned operand order wrong, corrupting results until
    // tier-up. Both verified on Xeon SPR; on Arm (SDOT) relaxed is correct
    // and much faster. So quantized kernels auto-pick relaxed only on Arm;
    // fp32 kernels (FMA) benefit everywhere.
    var isArm = /aarch64|arm64/.test(plv8.execute("select version()")[0].version);
    var wantRelaxed = meta.quant ? isArm : true;
    var use = flavor || ((relaxedOk && sums.wasm_relaxed && wantRelaxed) ? 'relaxed' : 'baseline');
    if (use === 'relaxed' && !sums.wasm_relaxed)
      plv8.elog(ERROR, 'no relaxed-simd wasm stored for ' + mkey);
    if (use === 'relaxed' && !relaxedOk)
      plv8.elog(ERROR, "this V8 has no relaxed SIMD; use flavor 'baseline'");
    var column = use === 'relaxed' ? 'wasm_relaxed' : 'wasm';
    var row = plv8.execute("select " + column + " || ''::bytea as wasm, encode(sha256(" + column +
      "), 'hex') as sum from pgt_model where key=$1", [mkey])[0];
    check('kernel', row && row.sum, sums[column]);
    var inst = new WebAssembly.Instance(new WebAssembly.Module(u8(row.wasm)));
    var ex = inst.exports;

    var restBytes = ex.n_rest_bytes(), qwBytes = ex.n_qw_bytes(), wordBytes = ex.n_word_bytes();
    if (ex.hidden() !== meta.H || ex.max_tokens() !== meta.maxn ||
        wordBytes !== meta.V * meta.H * (meta.quant ? 1 : 4))
      plv8.elog(ERROR, "the wasm stored for '" + mkey + "' was built for another model; run kernel/build.sh " +
        mkey + ' and load it again');

    // The word table goes at the end of the initial memory: past every static
    // and the stack, and the kernel never allocates, so nothing else uses the
    // pages added here. Do not go back to the linker's __heap_base. Rust 1.97
    // stopped exporting it, and the table then landed on address 0, over the
    // weights, with no error.
    var wordBase = ex.memory.buffer.byteLength;
    ex.memory.grow(Math.ceil(wordBytes / 65536));

    // Copies a table's chunks, in order, into wasm memory. The byte stream can
    // span several destination ranges (int8 models append the quantized linear
    // weights after the f32 part in pgt_rest); chunks may straddle the boundary.
    function loadInto(tbl, ranges) {
      var ri = 0, off = 0, n = 0;
      globalThis.__pgt2_sink = function (chunk, sum) {
        check(tbl, sum, sums[tbl][n++]);
        var c = u8(chunk), coff = 0;
        while (coff < c.length) {
          while (ri < ranges.length && off === ranges[ri].len) { ri++; off = 0; }
          if (ri >= ranges.length) plv8.elog(ERROR, tbl + ': more bytes than expected');
          var take = Math.min(c.length - coff, ranges[ri].len - off);
          new Uint8Array(ex.memory.buffer, ranges[ri].ptr + off, take).set(c.subarray(coff, coff + take));
          off += take; coff += take;
        }
      };
      // The inner query sorts references to the chunks, not the chunks. The
      // middle one reads each chunk once, for both arguments.
      try {
        plv8.execute("select pgt_load_chunk(c, encode(sha256(c), 'hex')) from (select chunk || ''::bytea as c from " +
          "(select chunk from " + tbl + " where key=$1 order by idx offset 0) a offset 0) b", [mkey]);
      } finally {
        delete globalThis.__pgt2_sink;
      }
      check(tbl, n, sums[tbl].length);
      while (ri < ranges.length && off === ranges[ri].len) { ri++; off = 0; }
      if (ri !== ranges.length)
        plv8.elog(ERROR, tbl + ' incomplete: range ' + ri + ' got ' + off + ' of ' + ranges[ri].len + ' bytes');
    }
    var restRanges = [{ ptr: ex.rest_ptr(), len: restBytes }];
    if (qwBytes > 0) restRanges.push({ ptr: ex.qw_ptr(), len: qwBytes });
    loadInto("pgt_rest", restRanges);
    loadInto("pgt_word", [{ ptr: wordBase, len: wordBytes }]);
    ex.set_word_base(wordBase);
    // only a matter of speed; kernels built before 0.5 do not have it
    if (ex.set_wide_tile) ex.set_wide_tile(isArm ? 1 : 0);
    ex.prep();  // int8 kernels precompute weight row sums

    var parsed = plv8.find_function('pgt_parse_vocab(text)')(mkey);
    for (var k in sums.vocab) check('tokenizer data', parsed.sums[k], sums.vocab[k]);
    check('tokenizer data', Object.keys(parsed.sums).length, Object.keys(sums.vocab).length);
    return { ex: ex, meta: meta, vocab: parsed.vocab, kind: parsed.kind, flavor: use,
             bytes: wordBytes + restBytes + qwBytes };
  }

  // Another session may commit a new version of the model between two of the
  // queries, and the parts would then come from different versions. Every load
  // writes a new pgt_model row, so its xmin tells; start over when it changed.
  var t0 = Date.now(), loaded, meta, problem;
  for (var attempt = 1; ; attempt++) {
    var row = plv8.execute("select xmin::text as version, meta::text as meta from pgt_model where key=$1", [mkey])[0];
    if (!row)
      plv8.elog(ERROR, "no model '" + mkey + "' in pgt_model; store it with: pg-transformers load " + mkey);
    meta = JSON.parse(row.meta) || {};
    if (meta.format !== FORMAT)
      plv8.elog(ERROR, "model '" + mkey + "' is stored in format " + (meta.format || 1) +
        ", these functions need format " + FORMAT + "; export and load it again: pg-transformers export " +
        mkey + " && pg-transformers load " + mkey);
    var cached = cache[mkey];
    if (cached && cached.meta.digest === meta.digest && (!flavor || cached.flavor === flavor))
      return 'already loaded (' + cached.flavor + ')';
    var tests = meta.selftest;
    if (!Array.isArray(tests) || tests.length < 2 || !(meta.min_cosine > 0 && meta.min_cosine <= 1) || !meta.sha256)
      plv8.elog(ERROR, "model '" + mkey + "' is stored without a self-test or checksums; load it again: " +
        'pg-transformers load ' + mkey);

    // left behind only if V8 was stopped in the middle of an earlier load,
    // which skips the finally blocks below
    Object.getOwnPropertySymbols(cache).forEach(function (s) { delete cache[s]; });
    delete globalThis.__pgt2_sink;

    // Releases before 0.4 kept their models in globalThis.__pgt, which nothing
    // here reads. Drop them first, or the session holds two models at once.
    // Only an old function that was running during the upgrade still looks
    // there; without this it would fail with an obscure TypeError.
    globalThis.__pgt = new Proxy({}, { get: function () {
      throw new Error('the pg-transformers functions were replaced while this call was running; ' +
        'run it again, or reconnect if the error stays');
    } });

    loaded = problem = null;
    try { loaded = readModel(meta); } catch (e) { problem = e; }
    if (problem && problem.sqlerrcode === CANCELED) throw problem;
    if (storedVersion() === row.version) { if (problem) throw problem; break; }
    if (attempt === 3)
      plv8.elog(ERROR, "model '" + mkey + "' was replaced " + attempt + ' times while it was being loaded; try again');
  }
  var use = loaded.flavor, kind = loaded.kind;

  // Self-test under a temporary key, with the code of the functions that serve
  // queries. It is compiled from their source because find_function wants EXECUTE
  // on them, and a role may have pgt_load without having all of them. The model is published under its own key only if it passes. The
  // temporary key is a Symbol, so no text that SQL passes can reach the model.
  var candidate = Symbol(mkey);
  cache[candidate] = loaded;
  try {
    var body = function (signature) {
      return plv8.execute("select prosrc || '' as src from pg_proc where oid = $1::regprocedure", [signature])[0].src;
    };
    var tokenize = new Function('mkey', 'input',
      body(kind === 'spm' ? 'pgt_tok_spm(text,text)' : 'pgt_tok_wordpiece(text,text)'));
    var embedIds = new Function('mkey', 'ids', body('pgt_embed_ids(text,int[])'));
    for (var t = 0; t < tests.length; t++) {
      var want = tests[t], label = "self-test of '" + mkey + "' (" + use + ') failed on text ' + (t + 1) + ': ';
      var got = tokenize(candidate, want.text);
      if (JSON.stringify(got) !== JSON.stringify(want.ids))
        plv8.elog(ERROR, label + 'token ids differ from the HuggingFace tokenizer; got ' +
          JSON.stringify(got).slice(0, 200) + ', expected ' + JSON.stringify(want.ids).slice(0, 200));
      var emb = embedIds(candidate, got);   // checks finite values and unit norm
      var dot = 0, ee = 0, ww = 0;
      for (var d = 0; d < emb.length; d++) {
        dot += emb[d] * want.emb[d]; ee += emb[d] * emb[d]; ww += want.emb[d] * want.emb[d];
      }
      var cos = dot / Math.sqrt(ee * ww);
      if (emb.length !== want.emb.length || !(cos >= meta.min_cosine))
        plv8.elog(ERROR, label + 'cosine with the PyTorch embedding is ' + cos + ', the minimum is ' +
          meta.min_cosine + '; the kernel or the weights are wrong');
    }
    cache[mkey] = cache[candidate];
  } finally {
    delete cache[candidate];
  }
  return 'loaded ' + mkey + ' (' + kind + ', ' + loaded.bytes +
         ' weight bytes, ' + (use === 'relaxed' ? 'relaxed-simd' : 'simd128') +
         ') in ' + (Date.now() - t0) + 'ms';
$js$;

-- Internal: pgt_load has SQL call this for every weight chunk; the sink it sets
-- up copies the chunk into wasm memory.
CREATE OR REPLACE FUNCTION pgt_load_chunk(chunk bytea, sum text) RETURNS void LANGUAGE plv8 AS $js$
  if (!globalThis.__pgt2_sink) plv8.elog(ERROR, 'pgt_load_chunk works only inside pgt_load');
  globalThis.__pgt2_sink(chunk, sum);
$js$;

-- Internal: reads a model's pgt_vocab rows and builds the lookup tables the
-- tokenizers use. Call it from plv8 through find_function; it returns
-- { kind, vocab, sums } as JavaScript objects, which SQL cannot show. sums has
-- the sha256 of each row, from the same query as the data it parsed.
--
-- The data comes from pg_transformers/tokenizer_data.py and maps.py, which
-- measure it from the HuggingFace tokenizers library. The tokenizers below must
-- use nothing else for character properties: plv8's reduced ICU has no working
-- String.normalize, non-ASCII toLowerCase or Unicode regex classes.
CREATE OR REPLACE FUNCTION pgt_parse_vocab(mkey text) RETURNS json LANGUAGE plv8 AS $js$
  // data || '': see the rules for reading tables in pgt_load
  var rows = plv8.execute("select kind, data, encode(sha256(convert_to(data, 'UTF8')), 'hex') as sum from " +
    "(select kind, data || '' as data from pgt_vocab where key=$1 offset 0) a", [mkey]), D = {}, sums = {};
  for (var i = 0; i < rows.length; i++) {
    var d = JSON.parse(rows[i].data);
    if (d.format !== 2)
      plv8.elog(ERROR, "the tokenizer data of '" + mkey + "' (" + rows[i].kind + ') has format ' +
        (d.format || 1) + ', these functions need format 2; export and load it again: ' +
        'pg-transformers export ' + mkey + ' && pg-transformers load ' + mkey);
    D[rows[i].kind] = d;
    sums[rows[i].kind] = rows[i].sum;
  }

  // [first, last, flags, ...] -> flags by code point; spaces get `spaceBit` too
  function flagTable(ranges, spaces, spaceBit) {
    var f = new Uint16Array(0x110000);
    for (var i = 0; i < ranges.length; i += 3) f.fill(ranges[i + 2], ranges[i], ranges[i + 1] + 1);
    for (i = 0; i < spaces.length; i++) f[spaces[i]] |= spaceBit;
    return f;
  }
  function pieceIds(pieces, out) {
    var ids = new Map(), longest = 0;
    for (var i = 0; i < pieces.length; i++) {
      if (pieces[i] === null) continue;
      ids.set(pieces[i], i);
      if (pieces[i].length > longest) longest = pieces[i].length;
    }
    out.ids = ids; out.longest = longest;   // longest in UTF-16 units
  }
  // Added tokens ("[SEP]", "<s>") written in the text become their id. They are
  // searched in the raw text, leftmost first and the longest on a tie; lstrip
  // and rstrip make a token swallow the spaces next to it.
  // eachPart calls text(part) and token(id) in order; text() returning true
  // means enough tokens were made, and stops it.
  function splitter(added, flags, spaceBit) {
    return function eachPart(input, text, token) {
      var next = added.map(function () { return -1; }), pos = 0, n = input.length;
      for (;;) {
        var hit = -1;
        for (var i = 0; i < added.length; i++) {
          if (next[i] < pos) {
            next[i] = input.indexOf(added[i].content, pos);
            if (next[i] < 0) next[i] = Infinity;
          }
          if (next[i] === Infinity) continue;
          if (hit < 0 || next[i] < next[hit] || (next[i] === next[hit] &&
              added[i].content.length > added[hit].content.length)) hit = i;
        }
        if (hit < 0) { if (pos < n) text(pos ? input.slice(pos) : input); return; }
        var a = added[hit], start = next[hit], stop = start + a.content.length;
        // every space character is a single UTF-16 unit
        if (a.lstrip) while (start > pos && flags[input.charCodeAt(start - 1)] & spaceBit) start--;
        if (a.rstrip) while (stop < n && flags[input.charCodeAt(stop)] & spaceBit) stop++;
        if (start > pos && text(input.slice(pos, start))) return;
        if (token(a.id)) return;
        pos = stop;
      }
    };
  }

  var v = {}, key, m;
  if (D.wordpiece) {
    var W = D.wordpiece, C = W.chars;
    pieceIds(W.pieces, v);
    v.cls = W.cls; v.sep = W.sep; v.unk = W.unk; v.prefix = W.prefix; v.maxChars = W.max_chars;
    v.flags = flagTable(C.flags, W.space, 32);
    v.map = new Map(); v.order = new Map(); v.hangul = C.hangul;
    for (key in C.map) v.map.set(+key, C.map[key]);
    for (key in C.order) v.order.set(+key, C.order[key]);
    v.eachPart = splitter(W.added, v.flags, 32);
    return { kind: 'wordpiece', vocab: v, sums: sums };
  }
  if (D.spm && D.nfkc) {
    var S = D.spm, N = D.nfkc;
    pieceIds(S.pieces, v);
    v.scores = Float64Array.from(S.scores);
    m = Infinity;
    for (i = 0; i < v.scores.length; i++) if (v.scores[i] < m) m = v.scores[i];
    v.unkScore = m - 10;
    v.unk = S.unk_id; v.cls = S.cls_id; v.sep = S.sep_id;
    v.flags = flagTable(N.graphemes.flags, N.space, 4096);
    v.linkerAlone = N.graphemes.linker_alone;
    v.map = new Map();
    for (key in N.map) v.map.set(key, N.map[key]);
    v.eachPart = splitter(S.added, v.flags, 4096);
    return { kind: 'spm', vocab: v, sums: sums };
  }
  plv8.elog(ERROR, "no tokenizer data for '" + mkey + "' in pgt_vocab; load it with: pg-transformers load " + mkey);
$js$;

-- WordPiece (BERT), cased or uncased. Port of the HF BertNormalizer,
-- BertPreTokenizer and WordPiece model. Returns int[] ids.
CREATE OR REPLACE FUNCTION pgt_tok_wordpiece(mkey text, input text) RETURNS int[] LANGUAGE plv8 AS $js$
  // pgt_tokenize has loaded the model, unless it is the one of 0.3 and the upgrade
  // was committed while it was running
  if (!globalThis.__pgt2 || !globalThis.__pgt2[mkey]) plv8.execute("select pgt_load($1)", [mkey]);
  var m = globalThis.__pgt2[mkey], V = m.vocab, MAX = m.meta.maxn - 1;   // room for [SEP]
  var flags = V.flags, map = V.map, order = V.order, sorts = order.size > 0;
  // same numbers as in pg_transformers/maps.py
  var SPACE = 1, DROP = 2, PAD = 4, PUNCT = 8, BARRIER = 16;
  var ids = [V.cls];
  var cur = '', curLen = 0;      // current word, and its length in code points
  var run = [], sorted = true;   // surviving accents waiting for canonical order

  function word(w, len) {
    if (ids.length >= MAX) return;
    if (len > V.maxChars) { ids.push(V.unk); return; }
    var first = ids.length, start = 0, n = w.length;
    while (start < n) {
      var end = Math.min(n, start + V.longest), id;
      for (; end > start; end--) {
        id = V.ids.get(start ? V.prefix + w.slice(start, end) : w.slice(0, end));
        if (id !== undefined) break;
      }
      if (end === start) { ids.length = first; ids.push(V.unk); return; }
      ids.push(id);
      start = end;
    }
  }
  function endWord() { if (curLen) { word(cur, curLen); cur = ''; curLen = 0; } }
  function emit(c) {
    var f = flags[c];
    if (f & SPACE) endWord();
    else if (f & PUNCT) { endWord(); word(String.fromCodePoint(c), 1); }
    else { cur += String.fromCodePoint(c); curLen++; }
  }
  function flushRun() {
    // one stable sort per run; inserting in place is quadratic on long runs
    if (!sorted) run.sort(function (a, b) { return a.k - b.k; });
    for (var i = 0; i < run.length; i++) emit(run[i].c);
    run = []; sorted = true;
  }
  function put(c) {
    if (!sorts) { emit(c); return; }
    var k = order.get(c);
    if (k === undefined) { if (run.length) flushRun(); emit(c); return; }
    if (run.length && run[run.length - 1].k > k) sorted = false;
    run.push({ k: k, c: c });
  }
  function text(s) {
    for (var i = 0; i < s.length && ids.length < MAX; i++) {
      var c = s.codePointAt(i);
      if (c > 0xFFFF) i++;
      var f = flags[c];
      if (f & DROP) continue;
      if (f & (SPACE | PAD | BARRIER)) {
        if (run.length) flushRun();
        if (f & BARRIER) continue;
        endWord();
        if (f & SPACE) continue;
      }
      if (V.hangul && c >= 0xAC00 && c <= 0xD7A3) {
        var h = c - 0xAC00, t = h % 28;
        put(0x1100 + Math.floor(h / 588));
        put(0x1161 + Math.floor(h % 588 / 28));
        if (t) put(0x11A7 + t);
      } else {
        var r = map.get(c);
        if (r === undefined) put(c);
        else for (var j = 0; j < r.length; j++) {
          var rc = r.codePointAt(j);
          if (rc > 0xFFFF) j++;
          put(rc);
        }
      }
      if (f & PAD) { if (run.length) flushRun(); endWord(); }
    }
    if (run.length) flushRun();
    endWord();
    return ids.length >= MAX;
  }
  V.eachPart(input, text, function (id) { ids.push(id); return ids.length >= MAX; });
  if (ids.length > MAX) ids.length = MAX;
  ids.push(V.sep);
  return ids;
$js$;

-- sentencepiece unigram (XLM-R). Port of what the HF fast tokenizer does, which
-- is not what sentencepiece itself does: Precompiled normalizer on grapheme
-- clusters, WhitespaceSplit, Metaspace, then Viterbi on each word.
CREATE OR REPLACE FUNCTION pgt_tok_spm(mkey text, input text) RETURNS int[] LANGUAGE plv8 AS $js$
  if (!globalThis.__pgt2 || !globalThis.__pgt2[mkey]) plv8.execute("select pgt_load($1)", [mkey]);
  var m = globalThis.__pgt2[mkey], V = m.vocab, MAX = m.meta.maxn - 1;   // room for </s>
  var flags = V.flags, map = V.map, pieces = V.ids, scores = V.scores;
  // same numbers as in pg_transformers/maps.py; SPACE is added by pgt_parse_vocab
  var JOINS = 1, EXTEND = 2, INCB_EXTEND = 4, LINKER = 8, CONSONANT = 16, PICTO = 32,
      PREPEND = 64, CONTROL = 128, HANGUL = 0x700, SPACE = 4096;
  var L = 0x100, VO = 0x200, T = 0x300, LV = 0x400, LVT = 0x500;
  var MARK = '\u2581', MARK_CODE = 0x2581;       // sentencepiece space marker
  var ids = [V.cls];
  var cur = '';                                  // current word, with its MARK
  var best = [], back = [], backId = [];

  // best segmentation of one word (Viterbi over UTF-16 offsets)
  function endWord() {
    var s = cur, n = s.length;
    cur = '';
    if (!n || ids.length >= MAX) return;
    for (var i = 0; i <= n; i++) { back[i] = -1; best[i] = 0; }
    for (i = 0; i < n; ) {
      var u = s.charCodeAt(i), step = u >= 0xD800 && u < 0xDC00 ? 2 : 1, single = false;
      var stop = Math.min(n, i + V.longest), base = best[i], id, sc;
      for (var j = i + 1; j <= stop; j++) {
        id = pieces.get(s.slice(i, j));
        if (id === undefined) continue;
        sc = base + scores[id];
        if (back[j] < 0 || sc > best[j]) { best[j] = sc; back[j] = i; backId[j] = id; }
        if (j === i + step) single = true;
      }
      if (!single) {                             // unknown character
        j = i + step; sc = base + V.unkScore;
        if (back[j] < 0 || sc > best[j]) { best[j] = sc; back[j] = i; backId[j] = V.unk; }
      }
      i += step;
    }
    var out = [];
    for (i = n; i > 0; i = back[i])              // a run of unknowns is one id
      if (backId[i] !== V.unk || out[out.length - 1] !== V.unk) out.push(backId[i]);
    for (i = out.length - 1; i >= 0 && ids.length < MAX; i--) ids.push(out[i]);
  }
  // normalized text -> words: split at spaces, every word starts with MARK, and
  // a MARK in the text starts a word too. Spaces and MARK are single units.
  function push(s) {
    for (var i = 0; i < s.length; i++) {
      var u = s.charCodeAt(i);
      if (flags[u] & SPACE) endWord();
      else if (u === MARK_CODE) { endWord(); cur = MARK; }
      else cur = (cur || MARK) + s[i];
    }
  }
  function pushChar(ch) {
    var r = map.get(ch);
    push(r === undefined ? ch : r);
  }
  function utf8Length(c) { return c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; }

  function text(s) {
    var n = s.length, i = 0;
    var picto = 0;       // 1 after a pictograph and extenders, 2 after a ZWJ behind them
    var linked = 0;      // GB9c: 1 after a consonant, 2 when a linker followed
    function see(c, f) { // context that rules GB9c and GB11 look back at
      picto = f & PICTO ? 1 : picto === 1 && f & EXTEND ? 1 : picto === 1 && c === 0x200D ? 2 : 0;
      if (f & LINKER) linked = linked || V.linkerAlone ? 2 : 0;
      else if (f & CONSONANT) linked = 1;
      else if (!(f & INCB_EXTEND)) linked = 0;
    }
    function joined(p, pf, c, f) {   // is there no cluster boundary between p and c?
      if (p === 13 && c === 10) return true;
      if ((pf | f) & CONTROL) return false;
      var a = pf & HANGUL, b = f & HANGUL;
      if (a && b && ((a === L && b !== T) || ((a === LV || a === VO) && (b === VO || b === T)) ||
                     ((a === LVT || a === T) && b === T))) return true;
      if (f & JOINS || pf & PREPEND) return true;
      if (f & CONSONANT) return linked === 2;
      return !!(f & PICTO) && picto === 2;
    }
    while (i < n && ids.length < MAX) {
      var c = s.codePointAt(i), f = flags[c], start = i, chars = 1, bytes = utf8Length(c);
      see(c, f);
      i += c > 0xFFFF ? 2 : 1;
      var first = i;
      while (i < n) {
        var d = s.codePointAt(i), g = flags[d];
        if (!joined(c, f, d, g)) break;
        see(d, g);
        chars++; bytes += utf8Length(d);
        i += d > 0xFFFF ? 2 : 1;
        c = d; f = g;
      }
      if (chars === 1) { pushChar(s.slice(start, i)); continue; }
      // a cluster of up to 5 bytes: the shortest entry that starts it replaces
      // ALL of it. Otherwise each character is looked up alone.
      var r = undefined, k;
      if (bytes < 6) for (k = first; ; k += s.codePointAt(k) > 0xFFFF ? 2 : 1) {
        r = map.get(s.slice(start, k));
        if (r !== undefined || k >= i) break;
      }
      if (r !== undefined) { push(r); continue; }
      for (k = start; k < i; ) {
        var w = s.codePointAt(k) > 0xFFFF ? 2 : 1;
        pushChar(s.slice(k, k + w));
        k += w;
      }
    }
    endWord();
    return ids.length >= MAX;
  }
  V.eachPart(input, text, function (id) { ids.push(id); return ids.length >= MAX; });
  ids.push(V.sep);
  return ids;
$js$;

-- pgt_tokenize, pgt_embed_ids and pgt_embed are STABLE, so that a query can use an
-- index with their result. Not IMMUTABLE: the result depends on the pgt_* tables,
-- and a generated column would then make pg_restore call the model before those
-- tables have their rows, which leaves the user's table empty.
CREATE OR REPLACE FUNCTION pgt_tokenize(mkey text, input text) RETURNS int[] LANGUAGE plv8 STABLE AS $js$
  if (input === null || input === undefined) plv8.elog(ERROR, 'pgt_tokenize: the text is NULL');
  if (!globalThis.__pgt2 || !globalThis.__pgt2[mkey]) plv8.execute("select pgt_load($1)", [mkey]);
  var kind = globalThis.__pgt2[mkey].kind;
  var fn = kind === 'spm' ? 'pgt_tok_spm(text,text)' : 'pgt_tok_wordpiece(text,text)';
  return plv8.find_function(fn)(mkey, input);
$js$;

-- Embeds token ids. Refuses ids the model has no row for, more ids than it has
-- positions for, and any result that is not a finite unit vector.
CREATE OR REPLACE FUNCTION pgt_embed_ids(mkey text, ids int[]) RETURNS float4[] LANGUAGE plv8 STABLE AS $js$
  if (!globalThis.__pgt2 || !globalThis.__pgt2[mkey]) plv8.execute("select pgt_load($1)", [mkey]);
  var m = globalThis.__pgt2[mkey], ex = m.ex, H = ex.hidden(), V = m.meta.V, max = ex.max_tokens();
  if (!ids || ids.length === 0) plv8.elog(ERROR, 'pgt_embed_ids: the id array is NULL or empty');
  var n = ids.length;
  if (n > max) plv8.elog(ERROR, 'pgt_embed_ids: ' + n + " ids, but '" + m.meta.key + "' takes at most " + max);
  for (var i = 0; i < n; i++)
    if (!Number.isInteger(ids[i]) || ids[i] < 0 || ids[i] >= V)
      plv8.elog(ERROR, 'pgt_embed_ids: id ' + ids[i] + ' at position ' + (i + 1) + " is not in 0.." + (V - 1));
  new Uint32Array(ex.memory.buffer, ex.ids_ptr(), n).set(ids);
  ex.forward(n);
  var out = Array.from(new Float32Array(ex.memory.buffer, ex.out_ptr(), H)), sq = 0;
  for (var d = 0; d < H; d++) sq += out[d] * out[d];
  if (!(Math.abs(Math.sqrt(sq) - 1) < 1e-3))   // also true for NaN and infinity
    plv8.elog(ERROR, "pgt_embed_ids: '" + m.meta.key + "' gave a vector of length " + Math.sqrt(sq) +
      ' instead of 1; the kernel or the weights are wrong');
  return out;
$js$;

-- STRICT: a NULL text gives a NULL embedding, so one does not abort a whole UPDATE
CREATE OR REPLACE FUNCTION pgt_embed(mkey text, input text) RETURNS float4[] LANGUAGE plv8 STABLE STRICT AS $js$
  var ids = plv8.find_function("pgt_tokenize(text,text)")(mkey, input);
  return plv8.find_function("pgt_embed_ids(text,int[])")(mkey, ids);
$js$;

-- throughput helper: embed each id-array `reps` times (skips tokenization)
CREATE OR REPLACE FUNCTION pgt_bench_ids(mkey text, id_arrays text, reps int) RETURNS float8 LANGUAGE plv8 AS $js$
  if (!globalThis.__pgt2 || !globalThis.__pgt2[mkey]) plv8.execute("select pgt_load($1)", [mkey]);
  var arrs = JSON.parse(id_arrays), emb = plv8.find_function("pgt_embed_ids(text,int[])");
  var t0 = Date.now();
  for (var r = 0; r < reps; r++) for (var i = 0; i < arrs.length; i++) emb(mkey, arrs[i]);
  return Date.now() - t0;
$js$;

-- pgt_load calls these two, which are new in 0.4. Give them to every role that
-- has pgt_load, or an upgrade would take the models away from it where the default
-- privileges give PUBLIC nothing. Where PUBLIC lost pgt_load, take them from PUBLIC.
DO $$ DECLARE r record; BEGIN
  FOR r IN
    WITH rights AS (
      SELECT p.oid::regprocedure AS fn, a.grantee
      FROM pg_proc p, aclexplode(coalesce(p.proacl, acldefault('f', p.proowner))) a
      WHERE a.privilege_type = 'EXECUTE')
    SELECT n.fn, l.grantee
    FROM rights l, unnest(ARRAY['pgt_load_chunk(bytea,text)', 'pgt_parse_vocab(text)']::regprocedure[]) n(fn)
    WHERE l.fn = 'pgt_load(text,text)'::regprocedure
    EXCEPT SELECT fn, grantee FROM rights
  LOOP
    EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO %s', r.fn,
      CASE r.grantee WHEN 0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(r.grantee)) END);
  END LOOP;
  IF NOT has_function_privilege('public', 'pgt_load(text,text)', 'execute') THEN
    REVOKE EXECUTE ON FUNCTION pgt_load_chunk(bytea, text), pgt_parse_vocab(text) FROM PUBLIC;
  END IF;
END $$;

-- The functions find each other and the tables by name. Fix the schema they look
-- in, so that they work under any search_path of the caller, and a caller cannot
-- put temporary tables in front of the real ones.
DO $$ DECLARE f regprocedure; BEGIN
  FOREACH f IN ARRAY ARRAY['pgt_load(text,text)', 'pgt_load_chunk(bytea,text)', 'pgt_parse_vocab(text)',
    'pgt_tok_wordpiece(text,text)', 'pgt_tok_spm(text,text)', 'pgt_tokenize(text,text)',
    'pgt_embed_ids(text,int[])', 'pgt_embed(text,text)', 'pgt_bench_ids(text,text,int)']::regprocedure[]
  LOOP
    EXECUTE format('ALTER FUNCTION %s SET search_path = pg_catalog, %I, pg_temp', f, current_schema());
    IF f::oid::text = ANY (string_to_array(current_setting('pgt.definer'), ' ')) THEN
      EXECUTE format('ALTER FUNCTION %s SECURITY DEFINER', f);
    END IF;
  END LOOP;
END $$;
