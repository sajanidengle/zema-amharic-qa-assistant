"""Run Adaption (Adaptive Data + Invent a Dataset + optional AutoScientist) on the Amharic Q&A dataset."""

from __future__ import annotations

import argparse
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

AMHARIC_BLUEPRINT = (
    "You are Zema, a helpful, accurate, and respectful Amharic question-answering assistant. "
    "Transform brief, passage-dependent, or extractive reading-comprehension QA pairs into clear, "
    "self-contained, well-structured questions and explanations written in natural Amharic using "
    "Ethiopic (Ge'ez) script. Remove boilerplate reading-comprehension prefixes so every prompt "
    "stands on its own, provide helpful complete answers, do not fabricate facts when uncertain, "
    "and avoid personal, confidential, or unsafe content."
)

INVENT_PROMPT = (
    "A high-quality Amharic (Ethiopic script, language code am) instruction-tuning Q&A dataset for "
    "everyday users in Ethiopia and the Amharic-speaking diaspora. Questions and answers must be "
    "written in natural, clear Amharic and cover practical topics missing from encyclopedic QA: "
    "public health literacy, agriculture and weather resilience, civic and public services, personal "
    "finance basics, education and study skills, and safe everyday technology usage. Each entry has "
    "a standalone user question (`prompt`) and a helpful, structured, plain-language Amharic "
    "explanation (`completion`) without unsafe, personal, or confidential content."
)


def extract_downloaded_records(download_path: Path) -> list[dict[str, Any]]:
    """Read downloaded JSONL/JSON or tar.gz parquet archive into normalized records."""
    rows: list[dict[str, Any]] = []
    if download_path.name.endswith(".tar.gz") or tarfile.is_tarfile(download_path):
        extract_dir = download_path.parent / f"{download_path.stem}_extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(download_path, "r:*") as tf:
            tf.extractall(extract_dir, filter="data")
        for pq_file in sorted(extract_dir.rglob("*.parquet")):
            df = pd.read_parquet(pq_file)
            rows.extend(df.to_dict(orient="records"))
        for jl_file in sorted(extract_dir.rglob("*.jsonl")):
            with jl_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rows.append(json.loads(line))
    else:
        with download_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def normalize_record(rec: dict[str, Any], origin: str, idx: int) -> dict[str, Any] | None:
    prompt = str(
        rec.get("enhanced_prompt") or rec.get("prompt") or rec.get("instruction") or ""
    ).strip()
    completion = str(
        rec.get("enhanced_completion")
        or rec.get("completion")
        or rec.get("response")
        or rec.get("output")
        or ""
    ).strip()
    if not prompt or not completion:
        return None
    return {
        "id": f"{origin}-{idx}",
        "prompt": prompt,
        "completion": completion,
        "language": "am",
        "origin": origin,
    }


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def safe_serialize(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, list):
        return [safe_serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: safe_serialize(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "__dict__"):
        return {k: safe_serialize(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapt and invent Amharic Q&A datasets with Adaption.")
    parser.add_argument("--seed-file", type=Path, default=DATA_DIR / "seed_train_for_adaption.jsonl")
    parser.add_argument("--seed-dataset-id", type=str, default=None, help="Reuse an already uploaded dataset ID.")
    parser.add_argument("--max-adapt-rows", type=int, default=None, help="Optional cap on seed rows adapted.")
    parser.add_argument("--invent-rows", type=int, default=300, help="Synthetic practical Amharic rows to invent.")
    parser.add_argument("--augment-domain-rows", type=int, default=0, help="Optional domain rows to augment.")
    parser.add_argument("--augment-general-rows", type=int, default=0, help="Optional general rows to augment.")
    parser.add_argument("--estimate-only", action="store_true", help="Estimate credits without running generation.")
    parser.add_argument("--skip-invent", action="store_true", help="Skip Invent a Dataset step.")
    parser.add_argument("--train-autoscientist", action="store_true", help="Also start optional AutoScientist training.")
    parser.add_argument("--autoscientist-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--timeout", type=int, default=3600, help="Wait timeout in seconds.")
    args = parser.parse_args()

    api_key = os.environ.get("ADAPTION_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ADAPTION_API_KEY is not set. Export your Adaption API key before running live adaptation."
        )

    from adaption import Adaption

    client = Adaption(api_key=api_key)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "seed_file": str(args.seed_file),
        "estimate_only": args.estimate_only,
        "adaptive_data": {},
        "invent_a_dataset": {},
        "autoscientist": None,
    }

    if not args.skip_invent:
        invent_est = client.datasets.invent(
            name="Zema Amharic Practical Q&A (Estimate)" if args.estimate_only else "Zema Amharic Practical Q&A",
            dataset_prompt=INVENT_PROMPT,
            rows=args.invent_rows,
            estimate=True,
        )
        report["invent_a_dataset"]["estimate"] = safe_serialize(invent_est)
        print("Invent estimate:", report["invent_a_dataset"]["estimate"], flush=True)

    if args.estimate_only:
        out_path = RESULTS_DIR / "adaption_estimate.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved estimate to {out_path}", flush=True)
        return

    # 1. Upload or reuse seed dataset
    if args.seed_dataset_id:
        seed_dataset_id = args.seed_dataset_id
        print(f"Reusing uploaded seed dataset: {seed_dataset_id}", flush=True)
    else:
        upload = client.datasets.upload_file(str(args.seed_file), name="zema_amharic_seed_1500")
        seed_dataset_id = upload.dataset_id
        print(f"Uploaded seed dataset: {seed_dataset_id}", flush=True)
    report["adaptive_data"]["uploaded_dataset_id"] = seed_dataset_id

    # 2. Launch Adaptive Data AND Invent a Dataset so both run concurrently on Adaption
    adapt_kwargs: dict[str, Any] = {
        "dataset_id": seed_dataset_id,
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "recipe_specification": {
            "recipes": {
                "prompt_rephrase": True,
                "deduplication": True,
                "reasoning_traces": False,
            }
        },
        "brand_controls": {
            "length": "detailed",
            "hallucination_mitigation": True,
            "blueprint": AMHARIC_BLUEPRINT,
        },
    }
    if args.max_adapt_rows:
        adapt_kwargs["job_specification"] = {"max_rows": args.max_adapt_rows}

    adapt_run = client.datasets.adapt(**adapt_kwargs)
    adapted_id = adapt_run.dataset_id or seed_dataset_id
    report["adaptive_data"]["adapt_run"] = safe_serialize(adapt_run)
    report["adaptive_data"]["adapted_dataset_id"] = adapted_id
    print(f"Started Adaptive Data job -> dataset_id={adapted_id}, run_id={adapt_run.run_id}", flush=True)

    invent_id = None
    if not args.skip_invent:
        invent_job = client.datasets.invent(
            name="Zema Amharic Practical Q&A",
            dataset_prompt=INVENT_PROMPT,
            rows=args.invent_rows,
        )
        invent_id = invent_job.id
        report["invent_a_dataset"]["launch"] = safe_serialize(invent_job)
        report["invent_a_dataset"]["dataset_id"] = invent_id
        print(f"Started Invent a Dataset job -> dataset_id={invent_id}", flush=True)

    # 3. Wait for Invent a Dataset first (usually finishes quickly) and download
    invented_rows: list[dict[str, Any]] = []
    if invent_id:
        invent_final = client.datasets.wait_for_completion(invent_id, timeout=args.timeout)
        invent_details = client.datasets.get(invent_id)
        report["invent_a_dataset"]["status"] = invent_final.status
        report["invent_a_dataset"]["row_count"] = invent_details.row_count
        print(f"Invent completed: status={invent_final.status}, rows={invent_details.row_count}", flush=True)

        invent_export_path = DATA_DIR / "invented_download.jsonl"
        inv_dl = client.datasets.download(dataset_id=invent_id, file_format="jsonl")
        inv_dl.write_to_file(str(invent_export_path))
        invented_rows = [
            norm
            for i, raw in enumerate(extract_downloaded_records(invent_export_path))
            if (norm := normalize_record(raw, "adaption_invent", i)) is not None
        ]
        write_jsonl(invented_rows, DATA_DIR / "invented_train.jsonl")
        print(f"Saved {len(invented_rows)} invented rows to data/invented_train.jsonl", flush=True)

    # 4. Wait for Adaptive Data job + evaluation summary
    adapted_final = client.datasets.wait_for_completion(adapted_id, timeout=args.timeout)
    try:
        client.datasets.wait_for_evaluation(adapted_id, timeout=600)
    except Exception as exc:
        print(f"wait_for_evaluation note: {exc}", flush=True)

    adapted_details = client.datasets.get(adapted_id)
    report["adaptive_data"]["status"] = adapted_final.status
    report["adaptive_data"]["row_count"] = adapted_details.row_count
    report["adaptive_data"]["evaluation_summary"] = safe_serialize(
        getattr(adapted_details, "evaluation_summary", None)
    )
    try:
        eval_detail = client.datasets.get_evaluation(adapted_id)
        report["adaptive_data"]["evaluation_detail"] = safe_serialize(eval_detail)
    except Exception as exc:
        print(f"get_evaluation note: {exc}", flush=True)

    print("Adaptive Data evaluation summary:", report["adaptive_data"]["evaluation_summary"], flush=True)

    # Optional augmentation
    download_target_id = adapted_id
    if args.augment_domain_rows > 0 or args.augment_general_rows > 0:
        aug_run = client.datasets.augment(
            dataset_id=adapted_id,
            domain_rows=args.augment_domain_rows,
            general_rows=args.augment_general_rows,
        )
        aug_id = aug_run.dataset_id or adapted_id
        aug_final = client.datasets.wait_for_completion(aug_id, timeout=args.timeout)
        aug_details = client.datasets.get(aug_id)
        report["adaptive_data"]["augmented_dataset_id"] = aug_id
        report["adaptive_data"]["augmented_status"] = aug_final.status
        report["adaptive_data"]["augmented_row_count"] = aug_details.row_count
        download_target_id = aug_id

    adapted_export_path = DATA_DIR / "adapted_download.jsonl"
    dl = client.datasets.download(dataset_id=download_target_id, file_format="jsonl")
    dl.write_to_file(str(adapted_export_path))
    adapted_rows = [
        norm
        for i, raw in enumerate(extract_downloaded_records(adapted_export_path))
        if (norm := normalize_record(raw, "adaption_adaptive_data", i)) is not None
    ]
    write_jsonl(adapted_rows, DATA_DIR / "adapted_train.jsonl")
    print(f"Saved {len(adapted_rows)} adapted rows to data/adapted_train.jsonl", flush=True)

    # 5. Merge adapted + invented dataset into final instruction-tuning corpus
    merged_rows = adapted_rows + invented_rows
    write_jsonl(merged_rows, DATA_DIR / "final_train.jsonl")
    report["final_merged_rows"] = len(merged_rows)

    # 6. Optional AutoScientist training
    if args.train_autoscientist:
        as_run = client.autoscientist.create(
            dataset_id=download_target_id,
            model=args.autoscientist_model,
            training_method="instruction",
            data_format="instruction",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        report["autoscientist"] = safe_serialize(as_run)
        print("AutoScientist run started:", report["autoscientist"], flush=True)

    report_path = RESULTS_DIR / "adaption_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Adaption report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
