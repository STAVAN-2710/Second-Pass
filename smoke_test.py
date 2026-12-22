"""
Smoke test for Step 1: Environment Setup.
Run locally (CPU) to check imports; run on cloud to verify CUDA.

Usage:
    uv run python smoke_test.py
"""

import sys

PASS = "PASS"
FAIL = "FAIL"
results = []


def check(label, fn):
    try:
        result = fn()
        print(f"  [{PASS}] {label}: {result}")
        results.append(True)
    except Exception as e:
        print(f"  [{FAIL}] {label}: {e}")
        results.append(False)


print(f"\n=== Second Pass — Smoke Test ===")
print(f"Python {sys.version}\n")

print("--- Core imports ---")
check("torch", lambda: __import__("torch").__version__)
check("transformers", lambda: __import__("transformers").__version__)
check("accelerate", lambda: __import__("accelerate").__version__)
check("sentence_transformers", lambda: __import__("sentence_transformers").__version__)
check("datasets", lambda: __import__("datasets").__version__)
check("evaluate", lambda: __import__("evaluate").__version__)

print("\n--- GPU check ---")
import torch
check("CUDA available", lambda: str(torch.cuda.is_available()))
if torch.cuda.is_available():
    check("CUDA device", lambda: torch.cuda.get_device_name(0))
    check("CUDA memory (GB)", lambda: f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}")
else:
    print("  [INFO] No CUDA GPU — expected on local Mac. Must be True on cloud.")

print("\n--- RAG-Retrieval vendor check ---")
import os
rag_path = os.path.join(os.path.dirname(__file__), "vendor", "RAG-Retrieval")
check("vendor/RAG-Retrieval exists", lambda: str(os.path.isdir(rag_path)))
check("train_reranker.py exists", lambda: str(
    os.path.isfile(os.path.join(rag_path, "rag_retrieval", "train", "reranker", "train_reranker.py"))
))

print("\n--- Data check ---")
data_path = os.path.join(os.path.dirname(__file__), "data", "msmarco_sample_1k.jsonl")
check("MS MARCO sample exists", lambda: str(os.path.isfile(data_path)))
if os.path.isfile(data_path):
    import json
    with open(data_path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    check("Sample row count", lambda: str(len(rows)))
    check("Sample keys", lambda: str(list(rows[0].keys())))

print(f"\n=== Results: {sum(results)}/{len(results)} checks passed ===\n")
if not all(results):
    sys.exit(1)
