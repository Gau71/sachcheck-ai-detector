"""Fetch the public datasets and the base model into ./data and ./models. Run with HF_HUB_DISABLE_XET=1 behind a strict proxy."""
from huggingface_hub import snapshot_download as s
import sys
for r,p in [("coai/ai-text-detection-training",None),("browndw/human-ai-parallel-corpus",["*.parquet"]),("saier/unarXive_imrad_clf",["data/*"]),("iitolstykh/LLMTrace_classification",None),("textsightai/ai-text-detection-benchmark-2026",None),("open-text-detector/heterogeneous-ai-spans",["data/all/*","LICENSE.md"]),("smksaha/apt-eval",None),("wasitaigeneratedcom/ai-detector-benchmark-2026-09",None),("WUJUNCHAO/DetectRL-X",["README.md","Ternary/trinary_general_open.json"])]:
    try: print(r,s(r,repo_type="dataset",local_dir="data/"+r.split('/')[1],allow_patterns=p),flush=True)
    except Exception as e: print(r,'ERR',str(e)[:300],flush=True)
for m in ["Oxidane/tmr-ai-text-detector","FacebookAI/roberta-base"]:
    try: print(m,s(m,local_dir="models/"+m.split('/')[1],allow_patterns=["*.json","*.txt","model.safetensors","README.md"]),flush=True)
    except Exception as e: print(m,'ERR',str(e)[:300],flush=True)
