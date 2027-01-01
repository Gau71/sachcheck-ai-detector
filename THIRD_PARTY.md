# Third-party parts

- Base model: Oxidane/tmr-ai-text-detector (MIT), built on FacebookAI/roberta-base (MIT).
- web/ort.mjs, web/ort.wasm: onnxruntime-web 1.23.2 (MIT). web/pdf.js, web/pdf.worker.js: pdfjs-dist 3.11.174 (Apache-2.0).
- The Python app uses PyMuPDF, which is AGPL-3.0 or commercial. Check this before a closed-source or commercial release.
- Training data, not included here: coai/ai-text-detection-training (no licence stated), browndw/human-ai-parallel-corpus (MIT),
  saier/unarXive_imrad_clf (CC BY-SA 4.0), WUJUNCHAO/DetectRL-X (MIT), iitolstykh/LLMTrace_classification (Apache-2.0),
  open-text-detector/heterogeneous-ai-spans (mixed terms), smksaha/apt-eval (MIT).
- Test data, not included: textsightai/ai-text-detection-benchmark-2026 (CC BY-SA 4.0), wasitaigeneratedcom/ai-detector-benchmark-2026-09 (mixed per row).
- Example text in web/setup.json: US Federal Reserve Beige Book, June 2019 (public domain), with passages written by Claude.
