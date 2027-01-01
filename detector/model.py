"""Turnitin-style scoring: every prose sentence is scored with its neighbours,
then the document % is the share of prose words in flagged sentences."""
import glob, json, os, re
import numpy as np
from .text import normalize, sentence_spans, is_prose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOW = 5          # sentences per window
MODAL = re.compile(r"\b(?:can|may|might|could|should|would)\b", re.I)
CONN = re.compile(r"\b(?:however|therefore|thus|similarly|moreover|furthermore|additionally|in addition|for example|consequently|overall)\b", re.I)


class Detector:
    def __init__(self, path=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        path = path or os.environ.get("DETECTOR_MODEL") or os.path.join(ROOT, "models", "onnx")
        so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("DETECTOR_THREADS", os.cpu_count() or 1))
        model = os.path.join(path, "model.onnx")
        if not os.path.exists(model):       # GitHub copy: the weights are stored in parts under web/
            parts = sorted(glob.glob(os.path.join(ROOT, "web", "model-*.bin")))
            if not parts: raise FileNotFoundError("Model weights not found: models/onnx/model.onnx or web/model-*.bin")
            model = b"".join(open(x, "rb").read() for x in parts)
        self.sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        self.tok.enable_truncation(320); self.tok.no_padding()
        self.cal = json.load(open(os.path.join(path, "calibration.json")))

    def logits(self, texts, bs=1):
        # int8 scales depend on the batch, so score one text at a time: same text, same score
        enc = [e.ids for e in self.tok.encode_batch(list(texts))]
        out = np.zeros(len(enc)); order = np.argsort([len(e) for e in enc])
        for i in range(0, len(order), bs):
            j = order[i:i + bs]; L = max(len(enc[k]) for k in j)
            x = np.ones((len(j), L), np.int64); m = np.zeros((len(j), L), np.int64)
            for r, k in enumerate(j): x[r, :len(enc[k])] = enc[k]; m[r, :len(enc[k])] = 1
            l = self.sess.run(None, {"input_ids": x, "attention_mask": m})[0]; out[j] = l[:, 1] - l[:, 0]
        return out

    def score_sentences(self, sents):
        """Context score per sentence: mean logit of all windows that contain it."""
        n = len(sents)
        if not n: return np.zeros(0)
        st = range(max(1, n - WINDOW + 1))
        w = self.logits([" ".join(sents[i:i + WINDOW]) for i in st])
        tot, cnt = np.zeros(n), np.zeros(n)
        for i in st: tot[i:i + WINDOW] += w[i]; cnt[i:i + WINDOW] += 1
        return tot / cnt

    def prob(self, z):
        """Logit -> 0..1 display score, with the flag threshold placed at 0.5."""
        return 1 / (1 + np.exp(-(np.asarray(z) - self.cal["threshold"]) / self.cal["temperature"]))

    def analyze(self, text):
        segs, off = [], 0
        for para in re.split(r"(\n\s*\n)", text):
            for a, b in sentence_spans(para):
                raw = para[a:b]; s = normalize(raw)
                segs.append(dict(start=off + a, end=off + b, raw=raw, norm=s, prose=is_prose(s)))
            off += len(para)
        pr = [s for s in segs if s["prose"]]
        z = self.score_sentences([s["norm"] for s in pr])
        for s, v, p in zip(pr, z, self.prob(z)):
            n = len(s["norm"].split()); t = []
            if not re.search(r"\d", s["norm"]): t.append("no numbers")
            if MODAL.search(s["norm"]): t.append("modal verb")
            if CONN.search(s["norm"]): t.append("connector")
            s.update(score=round(float(p), 3), flag=bool(p >= .5), words=n, tags=t)
        W = sum(s["words"] for s in pr); F = sum(s["words"] for s in pr if s["flag"])
        pct = round(100 * F / W) if W else 0
        warn = []
        if W < 300: warn.append("Fewer than 300 words of prose: the result is unreliable.")
        if 0 < pct < 20: warn.append("Scores of 1-19% have a higher rate of false flags.")
        if len(re.findall(r"[\u0900-\u097F]", text)) > 20: warn.append("Hindi text is not supported; the model was trained on English.")
        for s in segs: s.pop("norm")
        return dict(percent=pct, prose_words=W, flagged_words=F, sentences=segs, warnings=warn)
