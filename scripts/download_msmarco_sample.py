"""
Download a 1,000-row MS MARCO passage ranking sample for smoke testing.
Saves to data/msmarco_sample_1k.jsonl in RAG-Retrieval pointwise format:
  {"query": str, "content": str, "label": int}

label=1 means the passage is relevant to the query (positive).
label=0 means not relevant (negative — sampled from non-relevant passages).

Usage:
    uv run python scripts/download_msmarco_sample.py
"""

import json
import os
import random

random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_PATH = os.path.join(OUT_DIR, "msmarco_sample_1k.jsonl")

os.makedirs(OUT_DIR, exist_ok=True)

print("Loading MS MARCO v2.1 train split (streaming)...")
from datasets import load_dataset

ds = load_dataset(
    "microsoft/ms_marco",
    "v2.1",
    split="train",
    streaming=True,
)

rows = []
target = 1000  # 500 positives + 500 negatives

for example in ds:
    if len(rows) >= target:
        break

    query = example["query"]
    passages = example["passages"]  # dict with "passage_text" and "is_selected" lists

    texts = passages["passage_text"]
    labels = passages["is_selected"]

    # Collect positives and negatives from this query
    positives = [t for t, l in zip(texts, labels) if l == 1]
    negatives = [t for t, l in zip(texts, labels) if l == 0]

    if positives and negatives and len(rows) < target:
        rows.append({"query": query, "content": positives[0], "label": 1})
    if negatives and len(rows) < target:
        rows.append({"query": query, "content": random.choice(negatives), "label": 0})

print(f"Collected {len(rows)} rows")

with open(OUT_PATH, "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print(f"Saved to {OUT_PATH}")

# Quick sanity check
pos = sum(1 for r in rows if r["label"] == 1)
neg = sum(1 for r in rows if r["label"] == 0)
print(f"Positives: {pos}, Negatives: {neg}")
print(f"Sample row: {json.dumps(rows[0], ensure_ascii=False)[:120]}...")
