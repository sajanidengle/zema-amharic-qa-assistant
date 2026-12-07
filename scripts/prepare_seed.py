"""Download, audit, and normalize the MIT-licensed Henok/amharic-qa seed dataset.

Source: https://huggingface.co/datasets/Henok/amharic-qa
License: MIT (derived from AmQA: Amharic Question Answering Dataset)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "Henok/amharic-qa"
LICENSE_NAME = "MIT"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CONTEXT_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:context|passage|ጽሑፍ|አውድ)\s*:\s*", flags=re.IGNORECASE
)
QUESTION_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:question|ጥያቄ)\s*:\s*", flags=re.IGNORECASE
)


def extract_prompt_and_completion(row: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Normalize diverse AmQA column layouts into instruction-tuning (prompt, completion)."""
    meta: dict[str, Any] = {}

    if "prompt" in row and "completion" in row:
        prompt = str(row["prompt"]).strip()
        completion = str(row["completion"]).strip()
        return prompt, completion, meta

    if "instruction" in row and ("output" in row or "response" in row):
        prompt = str(row["instruction"]).strip()
        inp = str(row.get("input", "") or "").strip()
        if inp:
            meta["had_context"] = True
            prompt = f"{prompt}\n\n{inp}"
        completion = str(row.get("output") or row.get("response") or "").strip()
        return prompt, completion, meta

    if "question" in row and ("answer" in row or "answers" in row):
        question = str(row["question"]).strip()
        context = str(row.get("context", "") or "").strip()
        ans_raw = row.get("answer")
        if ans_raw is None and "answers" in row:
            ans_obj = row["answers"]
            if isinstance(ans_obj, dict) and "text" in ans_obj and ans_obj["text"]:
                ans_raw = ans_obj["text"][0]
            elif isinstance(ans_obj, list) and ans_obj:
                ans_raw = ans_obj[0]
        completion = str(ans_raw or "").strip()
        if context:
            meta["had_context"] = True
            meta["raw_context"] = context
        return question, completion, meta

    if "inputs" in row and "targets" in row:
        raw_input = str(row["inputs"]).strip()
        completion = str(row["targets"]).strip()
        # Henok/amharic-qa typically embeds question + context in `inputs`
        q_match = QUESTION_MARKER_RE.search(raw_input)
        c_match = CONTEXT_MARKER_RE.search(raw_input)
        if q_match and c_match:
            if q_match.start() < c_match.start():
                question = raw_input[q_match.end() : c_match.start()].strip()
                context = raw_input[c_match.end() :].strip()
            else:
                context = raw_input[c_match.end() : q_match.start()].strip()
                question = raw_input[q_match.end() :].strip()
            meta["had_context"] = bool(context)
            meta["raw_context"] = context
            return question, completion, meta
        meta["had_context"] = len(raw_input) > 220
        return raw_input, completion, meta

    # Fallback: take first two string columns
    str_cols = [k for k, v in row.items() if isinstance(v, str) and v.strip()]
    if len(str_cols) >= 2:
        return row[str_cols[0]].strip(), row[str_cols[1]].strip(), meta
    raise ValueError(f"Unsupported row schema keys: {list(row.keys())}")


def load_split_dataframe(repo_id: str, split_files: list[str], cache_dir: Path) -> pd.DataFrame:
    """Download and concatenate parquet/jsonl/csv files for a split."""
    frames: list[pd.DataFrame] = []
    for filename in split_files:
        local_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(cache_dir),
            )
        )
        suffix = local_path.suffix.lower()
        if suffix == ".parquet":
            frames.append(pd.read_parquet(local_path))
        elif suffix in {".jsonl", ".ndjson"}:
            frames.append(pd.read_json(local_path, lines=True))
        elif suffix == ".json":
            frames.append(pd.read_json(local_path))
        elif suffix == ".csv":
            frames.append(pd.read_csv(local_path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit Henok/amharic-qa seed data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-train-rows", type=int, default=1500, help="Cap train rows for Adaption upload.")
    parser.add_argument("--holdout-rows", type=int, default=200, help="Held-out eval rows never sent to adaptation.")
    args = parser.parse_args()

    cache_dir = args.data_dir / "raw_hf"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_files = list_repo_files(REPO_ID, repo_type="dataset")
    data_files = [
        f
        for f in all_files
        if f.lower().endswith((".parquet", ".jsonl", ".json", ".csv"))
        and not f.lower().endswith("dataset_infos.json")
    ]
    if not data_files:
        raise RuntimeError(f"No tabular data files found in {REPO_ID}: {all_files}")

    train_files = [f for f in data_files if "train" in f.lower()]
    eval_files = [f for f in data_files if any(s in f.lower() for s in ("validation", "valid", "val", "test"))]
    if not train_files:
        train_files = data_files

    train_df = load_split_dataframe(REPO_ID, train_files, cache_dir)
    eval_df = load_split_dataframe(REPO_ID, eval_files, cache_dir) if eval_files else pd.DataFrame()

    def convert_df(df: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, rec in enumerate(df.to_dict(orient="records")):
            prompt, completion, meta = extract_prompt_and_completion(rec)
            if not prompt and not completion:
                continue
            rows.append(
                {
                    "id": f"amqa-{split_name}-{idx}",
                    "prompt": prompt,
                    "completion": completion,
                    "split": split_name,
                    "language": "am",
                    "source": REPO_ID,
                    "license": LICENSE_NAME,
                    "had_context": bool(meta.get("had_context", False)),
                }
            )
        return rows

    train_records = convert_df(train_df, "train")
    eval_records = convert_df(eval_df, "eval")

    if not eval_records:
        # Carve deterministic holdout if repo had a single split
        eval_records = train_records[-args.holdout_rows :]
        train_records = train_records[: -args.holdout_rows]
    else:
        eval_records = eval_records[: args.holdout_rows]

    if args.max_train_rows and len(train_records) > args.max_train_rows:
        train_records = train_records[: args.max_train_rows]

    seed_train_path = args.data_dir / "seed_train.jsonl"
    eval_holdout_path = args.data_dir / "eval_holdout.jsonl"
    write_jsonl(train_records, seed_train_path)
    write_jsonl(eval_records, eval_holdout_path)

    # Also write minimal 2-column Adaption upload file (`prompt`, `completion`)
    adaption_upload_path = args.data_dir / "seed_train_for_adaption.jsonl"
    write_jsonl(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in train_records],
        adaption_upload_path,
    )

    manifest = {
        "source_repo": REPO_ID,
        "license": LICENSE_NAME,
        "discovered_files": data_files,
        "raw_train_columns": list(train_df.columns),
        "seed_train_rows": len(train_records),
        "eval_holdout_rows": len(eval_records),
        "outputs": {
            "seed_train": str(seed_train_path),
            "seed_train_for_adaption": str(adaption_upload_path),
            "eval_holdout": str(eval_holdout_path),
        },
    }
    manifest_path = args.data_dir / "seed_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
