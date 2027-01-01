"""Turnitin AI report PDF(s) -> prose sentences labelled by the cyan highlight."""
import json, re, sys
import pymupdf
sys.path.insert(0, __file__.rsplit("/scripts", 1)[0])
from detector.text import normalize, sentence_spans, is_prose


def cyan(p):
    return [x["rect"] for x in p.get_drawings() if x.get("fill") and abs(x["fill"][0] - .32) < .02
            and abs(x["fill"][1] - .78) < .02 and (x.get("fill_opacity") or 1) < .9]


def main(pdf, out):
    d, doc, rows, refs = pymupdf.open(pdf), None, [], False
    docs = []
    for p in d:
        txt = p.get_text()
        m = re.search(r"(\d+)% detected as AI", txt)
        if m:
            docs.append(dict(name=name, turnitin=int(m[1]), words=[])); refs = False; continue
        if "Document Details" in txt and "Submission ID" in txt:
            name = [l for l in txt.split("\n") if l.strip()][1]; continue
        hl = cyan(p)
        W = p.rect.width
        blocks = {}
        for w in p.get_text("words"):
            blocks.setdefault(w[5], []).append(w)
        for b, ws in blocks.items():
            t = " ".join(w[4] for w in ws)
            if "Submission ID" in t or "AI Writing Submission" in t: continue
            if re.match(r"(References|REFERENCES|R EFERENCES)\b", t): refs = True
            if refs: continue
            for w in ws:
                r = pymupdf.Rect(w[:4]); a = r.get_area() or 1
                f = sum((r & h).get_area() for h in hl if r.intersects(h)) / a > .3
                docs[-1]["words"].append((w[4], f, (p.number, b)))
    for D in docs:
        # join a block to the next one only when it does not end a sentence
        paras, cur, last = [], [], None
        for w in D["words"]:
            if last is not None and w[2] != last and (re.search(r"[.!?:]$", cur[-1][0]) or len(cur) < 9 or w[0][:1].isupper()):
                paras.append(cur); cur = []
            cur.append(w); last = w[2]
        paras.append(cur)
        for pi, ws in enumerate(paras):
            t, fl = "", []
            for i, (w, f, _) in enumerate(ws):
                if w.endswith("-") and len(w) > 2 and i + 1 < len(ws) and ws[i + 1][0][:1].islower():
                    w = w[:-1]; sep = ""
                else: sep = " "
                t += w + sep; fl += [f] * len(w + sep)
            for a, b in sentence_spans(t):
                s = normalize(t[a:b])
                if is_prose(s):
                    rows.append(dict(doc=D["name"], turnitin=D["turnitin"], para=pi, text=s,
                                     flag=round(sum(fl[a:b]) / max(1, b - a), 3)))
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for D in docs:
        R = [r for r in rows if r["doc"] == D["name"]]
        n = sum(len(r["text"].split()) for r in R)
        print(f'{D["name"]:28s} turnitin={D["turnitin"]}% sentences={len(R)} words={n} '
              f'flagged_sentences={100*sum(r["flag"]>.5 for r in R)/len(R):.0f}%')


main(sys.argv[1], sys.argv[2])
