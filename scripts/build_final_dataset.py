"""Build clean final instruction-tuning dataset from Adaption Adaptive Data + Invent a Dataset outputs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

QUESTION_SPLIT_RE = re.compile(r"(?:^|\n)\s*ጥያቄ\s*:\s*", flags=re.MULTILINE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def extract_standalone_question(raw_prompt: str) -> str:
    parts = QUESTION_SPLIT_RE.split(raw_prompt.strip())
    return parts[-1].strip() if parts else raw_prompt.strip()


def main() -> None:
    adapted_raw = load_jsonl(DATA_DIR / "adapted_download.jsonl")
    invented_raw = load_jsonl(DATA_DIR / "invented_download.jsonl")

    adapted_records: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for idx, r in enumerate(adapted_raw):
        standalone_q = extract_standalone_question(str(r.get("prompt", "")))
        enh_comp = str(r.get("enhanced_completion") or r.get("completion") or "").strip()
        if not standalone_q or not enh_comp:
            continue
        if standalone_q in seen_prompts:
            continue
        seen_prompts.add(standalone_q)
        adapted_records.append(
            {
                "id": f"adapt-v1-{idx}",
                "prompt": standalone_q,
                "completion": enh_comp,
                "language": "am",
                "origin": "adaption_adaptive_data",
                "source_dataset_id": "18034302-f764-46e8-8517-b84b57a985e1",
            }
        )

    invented_records: list[dict[str, Any]] = []
    for idx, r in enumerate(invented_raw):
        prompt = str(r.get("enhanced_prompt") or r.get("prompt") or "").strip()
        completion = str(r.get("enhanced_completion") or r.get("completion") or "").strip()
        if not prompt or not completion or prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        invented_records.append(
            {
                "id": f"invent-v1-{idx}",
                "prompt": prompt,
                "completion": completion,
                "language": "am",
                "origin": "adaption_invent",
                "source_dataset_id": "05c77dd6-ce78-4201-9511-4390ee3b11af",
            }
        )

    inv2_path = DATA_DIR / "invented_v2_download.jsonl"
    if inv2_path.exists():
        for idx, r in enumerate(load_jsonl(inv2_path)):
            prompt = str(r.get("enhanced_prompt") or r.get("prompt") or "").strip()
            completion = str(r.get("enhanced_completion") or r.get("completion") or "").strip()
            if not prompt or not completion or prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            invented_records.append(
                {
                    "id": f"invent-v2-{idx}",
                    "prompt": prompt,
                    "completion": completion,
                    "language": "am",
                    "origin": "adaption_invent_v2",
                    "source_dataset_id": "b55fdc96-e121-4217-89ce-7da66995c9c7",
                }
            )

    write_jsonl(adapted_records, DATA_DIR / "adapted_train.jsonl")
    write_jsonl(invented_records, DATA_DIR / "invented_train.jsonl")
    final_records = adapted_records + invented_records
    write_jsonl(final_records, DATA_DIR / "final_train.jsonl")
    print(
        f"Built adapted={len(adapted_records)}, invented={len(invented_records)}, final={len(final_records)}"
    )


if __name__ == "__main__":
    main()
