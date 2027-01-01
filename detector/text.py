"""Text cleaning shared by training, evaluation and the app.

Everything passes through the same normaliser so that the model cannot use
formatting leftovers (curly quotes, citation markers, ligatures) as a shortcut."""
import re
import unicodedata

_CITE = re.compile(r"\{\{[^}]*\}\}|\[\s*\d+(?:\s*[,;\u2013-]\s*(?:\[)?\d+)*\s*\]\}?|\[\s*\]")
_ABBR = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|etc|cf|vs|Fig|Figs|Eq|Eqs|Sec|Ref|Refs|Tab|No|Dr|Prof|Mr|Mrs|Ms|St|approx|resp|vol|pp)\.|\b[A-Z]\.)$")
_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def normalize(t):
    t = unicodedata.normalize("NFKC", t)
    t = t.translate({0x201C: '"', 0x201D: '"', 0x2018: "'", 0x2019: "'", 0xAD: None,
                     0x200B: None, 0x200C: None, 0x200D: None, 0xFEFF: None,
                     0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2212: "-"})
    t = re.sub(r"\s*[\u2013\u2014]\s*", " - ", t)
    t = re.sub(r"(?<=\d) - (?=\d)", "-", t)
    t = _CITE.sub(" ", t)
    t = re.sub(r"[*_#`]{1,3}", "", t)
    t = re.sub(r"(?:\s*[,;]){2,}", ",", t)
    t = re.sub(r"[,;]\s*(?=[.!?])", "", t)
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"\s+([,.;:!?])", r"\1", t).strip()


def sentence_spans(t):
    """(start, end) spans of the sentences in t."""
    out, s = [], 0
    for m in _SPLIT.finditer(t):
        if _ABBR.search(t[s:m.start()].rstrip("\"')]")):
            continue
        out.append((s, m.start()))
        s = m.end()
    if t[s:].strip():
        out.append((s, len(t)))
    return out


def sentences(t):
    return [t[a:b] for a, b in sentence_spans(t)]


def is_prose(s):
    """Turnitin scores running prose only: skip headings, captions, tables, references."""
    w = s.split()
    if len(w) < 6 or not re.search(r"[.!?][\"')\]]*$", s.strip()):
        return False
    if re.match(r"\s*(?:Fig(?:ure)?|Table|TABLE|Algorithm)\.?\s*[\dIVX]+", s):
        return False
    if re.search(r"https?://|doi\.org|\bpp\. ?\d|\bvol\. ?\d|arXiv:\d", s):
        return False
    alpha = sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z'\-/]*[,.;:!?)\"']*", x.lstrip("(\"'"))) for x in w)
    return alpha / len(w) > 0.6
