"""calibrate: pick the threshold on public validation HUMAN text only.
test: report (a) held-out public, (b) the owner's Turnitin reports, (c) new 2026 AI text."""
import sys, json, glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
ROOT = __file__.rsplit("/scripts", 1)[0]; sys.path.insert(0, ROOT)
from detector.model import Detector
from detector.text import normalize, sentences
CAL = os.environ.get("DETECTOR_MODEL", f"{ROOT}/models/onnx") + "/calibration.json"; OUTD = os.environ.get("RESULTS", f"{ROOT}/results"); TARGET_FPR = .015
ACAD = ["unarxive", "hape_acad", "detectrl_academic", "arxiv_paraphrase", "llmtrace_paper_abstract", "spans_paper"]


def met(y, z, t):
    y = np.asarray(y).astype(bool); f = z >= t; r, fp = f[y].mean(), f[~y].mean()
    return dict(n_ai=int(y.sum()), n_human=int((~y).sum()), auc=round(auc(y, z), 3), recall=round(r, 3), fpr=round(fp, 3),
                precision=round(f[y].sum() / max(1, f.sum()), 3), balanced_acc=round((r + 1 - fp) / 2, 3))


mode, data = sys.argv[1], sys.argv[2]
if mode == "calibrate":
    if not os.path.exists(CAL): json.dump(dict(threshold=0, temperature=1), open(CAL, "w"))
    D = Detector(); d = pd.read_parquet(data); v = d[(d.split == "val") & d.src.isin(ACAD)]
    h = v[v.label == 0].groupby("src").sample(350, random_state=1); a = v[v.label == 1].groupby("src").sample(100, random_state=1)
    zh, za = D.logits(h.text), D.logits(a.text); t = float(np.quantile(zh, 1 - TARGET_FPR))
    # temperature: median AI validation chunk displays as about 95%
    json.dump(dict(threshold=t, temperature=float(max(.3, (np.median(za) - t) / 3)), target_fpr=TARGET_FPR,
                   source="public validation human academic text"), open(CAL, "w"), indent=1)
    print(open(CAL).read()); print({s: round(float((zh[h.src.values == s] >= t).mean()), 3) for s in ACAD}, "val recall", (za >= t).mean())
if mode == "public":
    D = Detector(); t = D.cal["threshold"]; d = pd.read_parquet(data); R = {}
    d = d[(d.split == "test")]; d = d.sample(frac=1, random_state=2)
    u = d[d.gen == "gpt-5-nano"].head(250)          # generator never seen in training
    d = pd.concat([d[d.gen != "gpt-5-nano"].groupby(["src", "label"]).head(250), u])
    z = D.logits(d.text); y = d.label.values; ac = d.src.str.replace("_refined", "").isin(ACAD).values
    R["academic_all"] = met(y[ac], z[ac], t); R["non_academic_all"] = met(y[~ac], z[~ac], t)
    R["human_fpr_by_source"] = {s: round(float((z[(d.src == s) & (y == 0)] >= t).mean()), 3) for s in sorted(d.src[y == 0].unique())}
    R["ai_recall_by_source"] = {s: round(float((z[(d.src == s) & (y == 1)] >= t).mean()), 3) for s in sorted(d.src[y == 1].unique())}
    p = (d.src == "spans_paper") & (y == 1)
    R["ai_paragraph_in_real_paper_by_generator"] = {g: [round(float((z[p & (d.gen == g)] >= t).mean()), 3), int((p & (d.gen == g)).sum())] for g in d.gen[p].unique()}
    p = d.src == "arxiv_paraphrase"
    R["paraphrase_recall_by_generator"] = {g: [round(float((z[p & (d.gen == g)] >= t).mean()), 3), int((p & (d.gen == g)).sum())] for g in d.gen[p & (y == 1)].unique()}
    p = (d.src == "hape_acad") & (y == 1)
    R["full_paper_recall_by_generator"] = {g: [round(float((z[p & (d.gen == g)] >= t).mean()), 3), int((p & (d.gen == g)).sum())] for g in d.gen[p].unique()}
    json.dump(R, open(f"{OUTD}/a_public.json", "w"), indent=1); print(json.dumps(R, indent=1))
if mode == "turnitin":
    D = Detector(); t = D.cal["threshold"]; R = {}; rows = [json.loads(l) for l in open(data)]
    docs = list(dict.fromkeys(r["doc"] for r in rows)); Y, Z, G, SY, SZ, SG = [], [], [], [], [], []
    for dn in docs:
        r = [x for x in rows if x["doc"] == dn]; s = [x["text"] for x in r]; f = np.array([x["flag"] for x in r])
        P = [range(i, i + 3) for i in range(0, len(r) - 2, 3)]
        zp = D.logits([" ".join(s[i] for i in p) for p in P]); yp = np.array([f[list(p)].mean() for p in P])
        zs = D.score_sentences(s); w = np.array([len(x.split()) for x in s]); k = (yp > .98) | (yp < .02)
        Y += list(yp[k] > .5); Z += list(zp[k]); G += [dn] * k.sum(); SY += list(f > .5); SZ += list(zs); SG += [dn] * len(s)
        R[dn] = dict(turnitin_percent=r[0]["turnitin"], our_percent=round(100 * w[zs >= t].sum() / w.sum()), parts=met(yp[k] > .5, zp[k], t), sentences=met(f > .5, zs, t))
    Y, Z, SY, SZ = map(np.array, (Y, Z, SY, SZ)); R["ALL_parts_3_sentence"] = met(Y, Z, t); R["ALL_sentences_context"] = met(SY, SZ, t)
    rng = np.random.default_rng(0); B = [auc(Y[i], Z[i]) for i in (rng.integers(0, len(Y), len(Y)) for _ in range(500))]
    R["parts_auc_95ci"] = [round(float(x), 3) for x in np.quantile(B, [.025, .975])]
    json.dump(R, open(f"{OUTD}/b_turnitin.json", "w"), indent=1); print(json.dumps(R))
if mode == "new2026":
    D = Detector(); t = D.cal["threshold"]; L = lambda p: [json.loads(x) for f in glob.glob(f"{data}/data/{p}") for x in open(f)]
    a, h1, h2 = L("ai_*"), L("human_wiki*"), L("human_pmc*")
    sc = lambda R: D.logits([normalize(r["text"]) for r in R]); za, z1, z2 = sc(a), sc(h1), sc(h2); zh = np.r_[z1, z2]
    R = dict(all=met([1] * len(za) + [0] * len(zh), np.r_[za, zh], t), fpr_wikipedia=round(float((z1 >= t).mean()), 3), fpr_nonnative_papers=round(float((z2 >= t).mean()), 3),
             recall_by_generator={g: f'{sum(z >= t for z, r in zip(za, a) if r["source"] == g)}/{sum(r["source"] == g for r in a)}' for g in sorted({r["source"] for r in a})})
    json.dump(R, open(f"{OUTD}/c_new2026.json", "w"), indent=1); print(json.dumps(R, indent=1))
if mode == "wasitai":
    D = Detector(); t = D.cal["threshold"]; d = pd.read_parquet(f"{data}/data/benchmark.parquet")
    d = d[(d.lang == "en") & d.text_available & (d.words >= 50)]; z = D.logits([normalize(x) for x in d.text]); g = d.group.values
    h, a = d.label.values == "human", d.label.values == "ai"; k = h | a; e = np.isin(g, ["human/essay", "human/biomedical", "human/learner", "human/toefl_liang", "human/docs"])
    R = dict(raw_ai_vs_human=met(a[k], z[k], t), fpr_by_group={x: [round(float((z[g == x] >= t).mean()), 3), int((g == x).sum())] for x in sorted(set(g[h]))},
             recall_by_group={x: [round(float((z[g == x] >= t).mean()), 3), int((g == x).sum())] for x in sorted(set(g[~h]))},
             recall_raw_ai_by_vendor={x: [round(float((z[a & (d.vendor == x)] >= t).mean()), 3), int((a & (d.vendor == x)).sum())] for x in d.vendor[a].unique()})
    json.dump(R, open(f"{OUTD}/c2_wasitai2026.json", "w"), indent=1); print(json.dumps(R))
