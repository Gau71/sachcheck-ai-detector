"""Two reports cover two versions of one paper. How often does Turnitin give
near-identical sentences the same verdict? No model is involved."""
import json, sys, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score as ba
R = [json.loads(l) for l in open(sys.argv[1])]; docs = list(dict.fromkeys(r["doc"] for r in R))[:2]
a, b = ([r for r in R if r["doc"] == d] for d in docs)
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([r["text"] for r in R])
M = (v.transform([r["text"] for r in b]) @ v.transform([r["text"] for r in a]).T).toarray(); ok = M.max(1) >= .97
x = np.array([a[i]["flag"] > .5 for i in M.argmax(1)])[ok]; y = np.array([r["flag"] > .5 for r in b])[ok]
out = dict(docs=docs, pairs=int(ok.sum()), same_verdict=round(float((x == y).mean()), 3), flipped=int((x != y).sum()),
           balanced_acc_report1_predicts_report2=round(float(ba(y, x)), 3), balanced_acc_report2_predicts_report1=round(float(ba(x, y)), 3))
json.dump(out, open(__file__.rsplit("/scripts", 1)[0] + "/results/turnitin_self_consistency.json", "w"), indent=1); print(out)
