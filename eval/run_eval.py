"""Retrieval evaluation: hit@k and MRR on eval/questions.json (small, hand-written set)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.store import build_index


def evaluate(k: int = 3) -> dict:
    index = build_index(ROOT / "data" / "docs")
    qs = json.loads((ROOT / "eval" / "questions.json").read_text())
    hit = rr = 0.0
    misses = []
    for item in qs:
        sources = [h.chunk.source for h in index.search(item["q"], k)]
        if item["source"] in sources:
            hit += 1
            rr += 1 / (sources.index(item["source"]) + 1)
        else:
            misses.append(item["q"])
    n = len(qs)
    return {"questions": n, "k": k, f"hit@{k}": round(hit / n, 3), "mrr": round(rr / n, 3), "misses": misses}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
