"""Public datasets -> labelled chunks. Split is by source document, never by chunk.
The owner's Turnitin PDFs are NOT read here."""
import json, glob, random, hashlib, re, sys, os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
sys.path.insert(0, __file__.rsplit("/scripts", 1)[0])
from detector.text import normalize, sentences
S, OUT = sys.argv[1], sys.argv[2]
UNSEEN = "gpt-5-nano"          # generator kept out of training completely


def split_of(key):
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
    return "test" if h < 8 else "val" if h < 14 else "train"


def chunk(job):
    text, label, src, gen, split, cap = job
    rng = random.Random(hashlib.md5(text[:300].encode()).hexdigest())
    text = re.sub(r"^(?:hrase\.|Here(?:'s| is)[^\n]{0,120}:\s*)", "", text)
    ss = []
    for para in re.split(r"\n+", text):
        if src == "unarxive": para = re.sub(r"\{\{cite:[^}]*\}\}", "", para)
        for s in sentences(normalize(para) if "{{" not in para else re.sub(r"\s+", " ", para)):
            if "{{" in s or "\\" in s or "@x" in s: continue
            s = normalize(s)
            if 4 <= len(s.split()) <= 90 and s[-1] in ".!?\"')": ss.append(s)
    out, i = [], 0
    while i < len(ss) and len(out) < cap:
        k = rng.choice([2, 3, 3, 4, 5, 5, 6, 8])
        t = " ".join(ss[i:i + k]); i += k
        if 30 <= len(t.split()) <= 260: out.append(dict(text=t, label=label, src=src, gen=gen, split=split))
    return out


def jobs():
    for part in ("train", "test"):
        c = pd.read_parquet(f"{S}/ai-text-detection-training/data/{part}-00000-of-00001.parquet")
        key = None
        for r in c.itertuples():
            if r.label == 0: key = r.text
            sp = split_of(key)
            g = r.model_name.split("/")[-1].lower()
            if g == UNSEEN:
                if sp == "test": yield r.text, 1, "arxiv_paraphrase", g, "test", 2
                continue
            if random.random() < .6 or sp != "train": yield r.text, r.label, "arxiv_paraphrase", g, sp, 2
    for f in glob.glob(f"{S}/human-ai-parallel-corpus/text_data/*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            doc, g = r.doc_id.split("@"); genre = doc.split("_")[0]
            if genre in ("fic", "tvm", "spok"): continue
            sp = split_of(doc)
            if genre != "acad" and (sp != "train" or random.random() > .2): continue
            yield r.text, int("chunk" not in g), "hape_" + genre, g if "chunk" not in g else "human", sp, 8
    for f in ("train", "dev", "test"):
        for l in open(f"{S}/unarXive_imrad_clf/data/{f}.jsonl"):
            if f == "train" and random.random() > .09: continue
            r = json.loads(l)
            yield r["text"], 0, "unarxive", "human", {"dev": "val"}.get(f, f), 2
    seen = set()
    for r in json.load(open(f"{S}/DetectRL-X/Ternary/trinary_general_open.json")):
        if r["lang"] != "english" or r["domain"] in ("Novel", "SEO"): continue
        h = r["human_written_text"]; sp = split_of(h); ac = r["domain"] == "Academic"
        src = "detectrl_" + r["domain"].lower()
        if h not in seen: seen.add(h); yield h, 0, src, "human", sp, 4
        if ac or random.random() < .4:
            yield r["llm_generated_text"], 1, src, r["model"], sp, 2
            yield r["llm_refined_text"], 1, src + "_refined", r["model"], sp, 2
    for f, sp in (("train", "train"), ("valid", "val"), ("test", "test")):
        for l in open(f"{S}/LLMTrace_classification/{f}.jsonl"):
            r = json.loads(l)
            if r["lang"] != "eng" or r["data_type"] not in ("paper_abstract", "article", "factual", "news", "question"): continue
            p = 1 if r["data_type"] == "paper_abstract" else .25 if r["data_type"] == "article" else .12
            if random.random() > p * (1 if sp == "train" else .25): continue
            yield r["text"], int(r["label"] == "ai"), "llmtrace_" + r["data_type"], r["model"], sp, 2


if __name__ == "__main__":
    random.seed(42)
    with ProcessPoolExecutor(3) as ex:
        rows = [x for o in ex.map(chunk, jobs(), chunksize=300) for x in o]
    # the same passage must not sit in two splits
    rank, best = dict(test=0, val=1, train=2), {}
    for r in rows:
        k = r["text"][:120]
        if k not in best or rank[r["split"]] < rank[best[k]["split"]]: best[k] = r
    d = pd.DataFrame(best.values()).sample(frac=1, random_state=42)
    d.to_parquet(OUT)
    print(d.groupby(["src", "split", "label"]).size().unstack([1, 2], fill_value=0).to_string())
    print(d.groupby(["split", "label"]).size())
