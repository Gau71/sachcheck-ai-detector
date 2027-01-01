// Browser port of detector/text.py and detector/model.py. Keep the two in step.
const CITE = /\{\{[^}]*\}\}|\[\s*\d+(?:\s*[,;\u2013-]\s*(?:\[)?\d+)*\s*\]\}?|\[\s*\]/g;
const ABBR = /(?:\b(?:e\.g|i\.e|et al|etc|cf|vs|Fig|Figs|Eq|Eqs|Sec|Ref|Refs|Tab|No|Dr|Prof|Mr|Mrs|Ms|St|approx|resp|vol|pp)\.|\b[A-Z]\.)$/;
const SPLIT = /(?<=[.!?])["')\]]*\s+(?=["'(\[]?[A-Z0-9])/g;
const WINDOW = 5;

export function normalize(t) {
  return t.normalize('NFKC').replace(/[\u201C\u201D]/g, '"').replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u00AD\u200B-\u200D\uFEFF]/g, '').replace(/[\u2010-\u2012\u2212]/g, '-')
    .replace(/\s*[\u2013\u2014]\s*/g, ' - ').replace(/(?<=\d) - (?=\d)/g, '-').replace(CITE, ' ')
    .replace(/[*_#`]{1,3}/g, '').replace(/(?:\s*[,;]){2,}/g, ',').replace(/[,;]\s*(?=[.!?])/g, '')
    .replace(/\s+/g, ' ').replace(/\s+([,.;:!?])/g, '$1').trim();
}
export function spans(t) {
  const out = []; let s = 0;
  for (const m of t.matchAll(SPLIT)) {
    if (ABBR.test(t.slice(s, m.index).replace(/["')\]]+$/, ''))) continue;
    out.push([s, m.index]); s = m.index + m[0].length;
  }
  if (t.slice(s).trim()) out.push([s, t.length]);
  return out;
}
export function isProse(s) {
  const w = s.split(/\s+/).filter(Boolean);
  if (w.length < 6 || !/[.!?]["')\]]*$/.test(s.trim())) return false;
  if (/^\s*(?:Fig(?:ure)?|Table|TABLE|Algorithm)\.?\s*[\dIVX]+/.test(s)) return false;
  if (/https?:\/\/|doi\.org|\bpp\. ?\d|\bvol\. ?\d|arXiv:\d/.test(s)) return false;
  return w.filter(x => /^[A-Za-z][A-Za-z'\-/]*[,.;:!?)"']*$/.test(x.replace(/^[("']+/, ''))).length / w.length > .6;
}

// RoBERTa byte-level BPE
export function tokenizer({ vocab, merges }) {
  const rank = new Map(merges.map((m, i) => [m, i])), enc = new TextEncoder(), b2u = {}, memo = new Map();
  let n = 0;
  for (let b = 0; b < 256; b++) b2u[b] = String.fromCharCode((b > 32 && b < 127) || (b > 160 && b !== 173) ? b : 256 + n++);
  const word = w => {
    if (memo.has(w)) return memo.get(w);
    let p = [...enc.encode(w)].map(b => b2u[b]);
    while (p.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i < p.length - 1; i++) { const r = rank.get(p[i] + ' ' + p[i + 1]); if (r < best) { best = r; at = i; } }
      if (at < 0) break;
      const a = p[at], b = p[at + 1], q = [];
      for (let i = 0; i < p.length; i++) if (p[i] === a && p[i + 1] === b) { q.push(a + b); i++; } else q.push(p[i]);
      p = q;
    }
    const ids = p.map(x => vocab[x] ?? 3); memo.set(w, ids); return ids;
  };
  return t => [0, ...(t.match(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu) || []).flatMap(word).slice(0, 318), 2];
}

export function split(text) {
  const segs = []; let off = 0;
  for (const para of text.split(/(\n\s*\n)/)) {
    for (const [a, b] of spans(para)) { const raw = para.slice(a, b), norm = normalize(raw); segs.push({ start: off + a, end: off + b, raw, norm, prose: isProse(norm) }); }
    off += para.length;
  }
  return segs;
}
const MODAL = /\b(?:can|may|might|could|should|would)\b/i;
const CONN = /\b(?:however|therefore|thus|similarly|moreover|furthermore|additionally|in addition|for example|consequently|overall)\b/i;

// logit(text) -> Promise<number>; onStep(done, total) may return false to stop
export async function analyze(text, logit, cal, onStep) {
  const segs = split(text), pr = segs.filter(s => s.prose), n = pr.length, tot = Array(n).fill(0), cnt = Array(n).fill(0);
  const W = n ? Math.max(1, n - WINDOW + 1) : 0;
  for (let i = 0; i < W; i++) {
    const z = await logit(pr.slice(i, i + WINDOW).map(s => s.norm).join(' '));
    for (let j = i; j < Math.min(n, i + WINDOW); j++) { tot[j] += z; cnt[j]++; }
    if (await onStep?.(i + 1, W) === false) return null;
  }
  let words = 0, flagged = 0;
  pr.forEach((s, i) => {
    s.score = 1 / (1 + Math.exp(-(tot[i] / cnt[i] - cal.threshold) / cal.temperature)); s.flag = s.score >= .5;
    const c = s.norm.split(/\s+/).length; words += c; if (s.flag) flagged += c;
    s.tags = [!/\d/.test(s.norm) && 'koi number nahi', MODAL.test(s.norm) && 'can/may/should jaisa shabd', CONN.test(s.norm) && 'however/therefore jaisa connector'].filter(Boolean);
  });
  return { percent: words ? Math.round(100 * flagged / words) : 0, words, flagged, sents: segs.map(({ norm, ...s }) => s) };
}
