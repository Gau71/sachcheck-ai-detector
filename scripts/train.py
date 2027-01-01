"""Fine-tune a RoBERTa detector on chunks. CPU (bf16) or CUDA."""
import argparse, sys, time, random, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MIX = {  # src -> (human, ai) training examples; weighted toward full-paper prose
    "unarxive": (20000, 0), "hape_acad": (7800, 12000), "arxiv_paraphrase": (6000, 9000),
    "detectrl_academic": (4500, 4400), "detectrl_academic_refined": (0, 4200),
    "llmtrace_paper_abstract": (3000, 5000), "llmtrace_article": (1000, 1500), "llmtrace_factual": (500, 700),
    "llmtrace_news": (500, 600), "llmtrace_question": (500, 600), "detectrl_wiki": (800, 500),
    "detectrl_wiki_refined": (0, 500), "detectrl_news": (500, 300), "detectrl_news_refined": (0, 300),
    "detectrl_webtext": (500, 300), "detectrl_webtext_refined": (0, 300), "hape_blog": (500, 500), "hape_news": (500, 500)}

a = argparse.ArgumentParser()
a.add_argument("--data"); a.add_argument("--base"); a.add_argument("--out")
a.add_argument("--lr", type=float, default=2e-5); a.add_argument("--bs", type=int, default=32)
a.add_argument("--freeze", type=int, default=4); a.add_argument("--frac", type=float, default=1.0)
a.add_argument("--extra", action="store_true", help="add all stage-2 sources")
a = a.parse_args()
random.seed(0); torch.manual_seed(0); np.random.seed(0)
cuda = torch.cuda.is_available(); dev = "cuda" if cuda else "cpu"
d = pd.read_parquet(a.data)
tr = pd.concat([d[(d.split == "train") & (d.src == s) & (d.label == y)].pipe(lambda x: x.sample(min(len(x), int(n * a.frac)), random_state=0))
                for s, ny in MIX.items() for y, n in enumerate(ny) if n])
if a.extra:
    e = d[(d.split == "train") & d.src.isin(["spans_paper", "spans_general", "apt_polish"])]
    tr = pd.concat([tr, e.groupby(["src", "label"]).sample(frac=1, random_state=0).groupby(["src", "label"]).head(5000)])
va = d[d.split == "val"].groupby(["src", "label"], group_keys=False).sample(frac=1, random_state=0)
va = va.groupby(["src", "label"]).head(60)
tk = AutoTokenizer.from_pretrained(a.base)
m = AutoModelForSequenceClassification.from_pretrained(
    a.base, num_labels=2, attn_implementation="eager" if not cuda else "sdpa",
    # one epoch, and dropout is very slow on CPU
    **({} if cuda else dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))).to(dev)
for p in list(m.roberta.embeddings.parameters()) + [p for l in m.roberta.encoder.layer[:a.freeze] for p in l.parameters()]:
    p.requires_grad = False
ids = tk(tr.text.tolist(), truncation=True, max_length=320)["input_ids"]; ys = tr.label.tolist()
order = list(range(len(ids))); random.shuffle(order)
batches = []
for i in range(0, len(order), a.bs * 50):           # length buckets inside shuffled blocks
    blk = sorted(order[i:i + a.bs * 50], key=lambda j: len(ids[j]))
    bb = [blk[k:k + a.bs] for k in range(0, len(blk), a.bs)]; random.shuffle(bb); batches += bb
dec = [p for n, p in m.named_parameters() if p.requires_grad and p.ndim > 1]
nod = [p for n, p in m.named_parameters() if p.requires_grad and p.ndim <= 1]
opt = torch.optim.AdamW([dict(params=dec, weight_decay=.01), dict(params=nod, weight_decay=0)], lr=a.lr)
N = len(batches); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (.06 * N)) * max(.02, 1 - s / N))


def score(T):
    m.eval(); o = np.zeros(len(T)); ix = np.argsort([len(t) for t in T])
    for i in range(0, len(T), 64):
        j = ix[i:i + 64]; b = tk([T[k] for k in j], truncation=True, max_length=320, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16): l = m(**b).logits.float()
        o[j] = (l[:, 1] - l[:, 0]).cpu()
    m.train(); return o


print("train", len(ids), "steps", N, "val", len(va), flush=True)
t0 = time.time(); run = 0; m.train()
for s, b in enumerate(batches):
    L = max(len(ids[j]) for j in b)
    x = torch.tensor([ids[j] + [tk.pad_token_id] * (L - len(ids[j])) for j in b], device=dev)
    y = torch.tensor([ys[j] for j in b], device=dev)
    with torch.autocast(dev, dtype=torch.bfloat16):
        l = m(input_ids=x, attention_mask=(x != tk.pad_token_id).long()).logits
    loss = torch.nn.functional.cross_entropy(l.float(), y, label_smoothing=.03)
    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    run = .98 * run + .02 * loss.item() if s else loss.item()
    if s % 25 == 0: print(f"step {s}/{N} loss {run:.3f} ex/s {(s+1)*a.bs/(time.time()-t0):.1f}", flush=True)
    if (s + 1) % 600 == 0 or s + 1 == N:
        v = score(va.text.tolist()); ac = va.src.str.contains("acad|arxiv|abstract|paper").values; h = v[(va.label.values == 0) & ac]
        print(f"VAL {s+1} auc {roc_auc_score(va.label, v):.4f} academic auc {roc_auc_score(va.label[ac], v[ac]):.4f} "
              f"academic recall@2%FPR {(v[(va.label.values==1)&ac] > np.quantile(h,.98)).mean():.3f}", flush=True)
        m.save_pretrained(a.out); tk.save_pretrained(a.out)
