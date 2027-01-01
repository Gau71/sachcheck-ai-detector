"""python predict.py "text"   or   python predict.py --file paper.txt"""
import sys
from detector.model import Detector
t = open(sys.argv[2], encoding="utf-8").read() if sys.argv[1] == "--file" else " ".join(sys.argv[1:])
r = Detector().analyze(t)
print(f"AI-written estimate: {r['percent']}% of {r['prose_words']} prose words")
for w in r["warnings"]: print("Note:", w)
for s in r["sentences"]:
    if s["prose"]: print(f"{'AI ' if s['flag'] else '   '}{s['score']:.2f}  {' '.join(s['raw'].split())}")
