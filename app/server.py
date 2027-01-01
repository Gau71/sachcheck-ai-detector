"""Local web app. Text never leaves this machine."""
import io, os, re, sys
from collections import Counter
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from detector.model import Detector
app, det, MAX = FastAPI(), Detector(), 30000


class Body(BaseModel):
    text: str


def run(text):
    n = len(text.split())
    if n < 30: raise HTTPException(400, "Please give at least 30 words (300 or more is best).")
    if n > MAX: raise HTTPException(400, f"Too long: {n} words. The limit is {MAX}.")
    return det.analyze(text)


def pdf_text(data):
    import pymupdf
    pages = [[b for b in p.get_text("blocks") if not b[6]] for p in pymupdf.open(stream=data, filetype="pdf")]
    key = lambda b: re.sub(r"\d+", "#", b[4]).strip()
    seen = Counter(k for bl in pages for k in {key(b) for b in bl})
    out = []
    for bl in pages:
        for b in bl:
            if seen[key(b)] >= 3: continue      # running headers and footers
            t = re.sub(r"(\w)-\n(?=[a-z])", r"\1", b[4]).replace("\n", " ").strip()
            if re.match(r"(?:\d+\.?\s*)?(References|REFERENCES|Bibliography)\b", t): return "\n\n".join(out)
            if out and t[:1].islower() and not re.search(r"[.!?:]$", out[-1]): out[-1] += " " + t
            elif t: out.append(t)
    return "\n\n".join(out)


@app.get("/")
def home(): return FileResponse(os.path.join(HERE, "index.html"))


@app.post("/api/analyze")
def analyze(b: Body): return run(b.text)


@app.post("/api/upload")
def upload(file: UploadFile):
    data = file.file.read(20_000_001)
    if len(data) > 20_000_000: raise HTTPException(400, "The file is larger than 20 MB.")
    name = (file.filename or "").lower()
    try:
        if name.endswith(".pdf"): text = pdf_text(data)
        elif name.endswith(".docx"):
            import docx
            text = "\n\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
        elif name.endswith((".txt", ".md")): text = data.decode("utf-8", "replace")
        else: raise HTTPException(400, "Use a PDF, DOCX or TXT file.")
    except HTTPException: raise
    except Exception: raise HTTPException(400, "This file could not be read.")
    if not text.strip(): raise HTTPException(400, "No text found. Scanned PDFs need OCR first.")
    return run(text)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
