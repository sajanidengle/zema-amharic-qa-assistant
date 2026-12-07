"""Extract clean standalone Amharic questions (without passage wrappers) for Adaptive Data Iteration 2."""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def main() -> None:
    seed_path = DATA_DIR / "seed_train.jsonl"
    rows = [json.loads(line) for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    seen_prompts: set[str] = set()
    standalone_rows: list[dict[str, str]] = []
    for row in rows:
        raw_prompt = str(row["prompt"]).strip()
        question = re.split(r"ጥያቄ\s*:\s*", raw_prompt)[-1].strip()
        completion = str(row["completion"]).strip()
        if not question or not completion or question in seen_prompts:
            continue
        seen_prompts.add(question)
        standalone_rows.append({"prompt": question, "completion": completion})
        if len(standalone_rows) >= 500:
            break

    out_path = DATA_DIR / "seed_standalone_500.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for r in standalone_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(standalone_rows)} unique standalone Amharic Q&A rows to {out_path}")


if __name__ == "__main__":
    main()
