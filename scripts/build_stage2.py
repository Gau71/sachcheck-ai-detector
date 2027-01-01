"""Stage 2 data: 2026-model paragraphs inside real paper prose, plus AI-polished text.
Writes chunks2.parquet = stage-1 chunks + these. Owner's Turnitin PDFs are NOT read."""
import sys, json, random, importlib.util
import pandas as pd
ROOT = __file__.rsplit("/scripts", 1)[0]; sys.argv = [sys.argv[0], *sys.argv[1:]]
spec = importlib.util.spec_from_file_location("bd", ROOT + "/scripts/build_data.py"); bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)
S, OLD, OUT = sys.argv[1:4]; rows = []
for f, sp in (("train", "train"), ("validation", "val"), ("test", "test")):
    for r in pd.read_parquet(f"{S}/heterogeneous-ai-spans/data/all/{f}.parquet").itertuples():
        src = "spans_paper" if r.source_dataset == "jmlr_pre2015" else "spans_general"
        if r.kind == "human_control":
            rows += bd.chunk((r.text, 0, src, "human", sp, 6)); continue
        for s in (json.loads(r.spans) if isinstance(r.spans, str) else r.spans):
            if s["label"] != "human": rows += bd.chunk((r.text[s["start"]:s["end"]], 1, src, r.requested_model, sp, 6))
d = pd.read_csv(f"{S}/apt-eval/merged_apt_eval_dataset.csv")
o = pd.read_csv(f"{S}/apt-eval/original.csv"); print("apt original", list(o.columns), len(o))
key = [c for c in o.columns if o[c].astype(str).str.len().mean() > 200][0]
for i, t in zip(o["id"] if "id" in o else o.index, o[key]): rows += bd.chunk((str(t), 0, "apt_polish", "human", bd.split_of(f"apt{i}"), 3))
for r in d.itertuples():
    if r.polishing_degree == "major" or r.polishing_percent >= 50: rows += bd.chunk((str(r.generation), 1, "apt_polish", r.polisher, bd.split_of(f"apt{r.id}"), 2))
n = pd.DataFrame(rows).drop_duplicates("text"); print(n.groupby(["src", "split", "label"]).size().unstack([1, 2], fill_value=0).to_string()); print(n.gen.value_counts().to_dict())
old = pd.read_parquet(OLD); pd.concat([old, n[~n.text.isin(set(old.text))]]).to_parquet(OUT)
