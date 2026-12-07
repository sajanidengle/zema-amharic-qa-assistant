"""Quick CLI demo comparing Before (seed) vs After (Adaption-improved) answers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def best_match(query: str, records: list[dict[str, Any]]) -> tuple[float, dict[str, Any]] | None:
    if not records:
        return None
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    mat = vec.fit_transform([str(r.get("prompt", "")) for r in records])
    sims = cosine_similarity(vec.transform([query]), mat).flatten()
    idx = int(sims.argmax())
    return float(sims[idx]), records[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI demo for Zema Amharic Q&A Assistant.")
    parser.add_argument("question", nargs="?", default="የኢትዮጵያ ዋና ከተማ ማን ናት?")
    args = parser.parse_args()

    seed = load_jsonl(DATA_DIR / "seed_train.jsonl")
    adapted = load_jsonl(DATA_DIR / "final_train.jsonl")

    print(f"Question: {args.question}\n")
    s_match = best_match(args.question, seed)
    if s_match:
        sim, row = s_match
        print(f"[Before - Seed] (sim={sim:.3f})\n  Prompt: {row['prompt']}\n  Answer: {row['completion']}\n")
    else:
        print("[Before - Seed] Not found. Run scripts/prepare_seed.py first.\n")

    a_match = best_match(args.question, adapted)
    if a_match:
        sim, row = a_match
        print(
            f"[After - Adaption ({row.get('origin')})] (sim={sim:.3f})\n"
            f"  Prompt: {row['prompt']}\n  Answer: {row['completion']}\n"
        )
    else:
        print("[After - Adaption] Not found yet. Run scripts/run_adaption.py with ADAPTION_API_KEY.\n")


if __name__ == "__main__":
    main()
