"""Iteration 2 Adaption runner: Standalone Amharic Adaptive Data (500 rows) + Invent with Amharic translation (100 rows)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from adaption import Adaption

from run_adaption import (
    AMHARIC_BLUEPRINT,
    DATA_DIR,
    RESULTS_DIR,
    extract_downloaded_records,
    normalize_record,
    safe_serialize,
    write_jsonl,
)


def poll_until_done(client: Adaption, dataset_id: str, label: str, timeout: int = 2400) -> str:
    start = time.time()
    interval = 10
    while True:
        st = client.datasets.get_status(dataset_id)
        pct = getattr(getattr(st, "progress", None), "percent", None)
        print(f"[{label}] status={st.status} row_count={st.row_count} progress={pct}", flush=True)
        if st.status in {"succeeded", "failed"}:
            return st.status
        if time.time() - start > timeout:
            raise TimeoutError(f"{label} ({dataset_id}) timed out in status={st.status}")
        time.sleep(interval)


def main() -> None:
    api_key = os.environ["ADAPTION_API_KEY"]
    client = Adaption(api_key=api_key)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    seed_v2_file = DATA_DIR / "seed_standalone_500.jsonl"
    up = client.datasets.upload_file(str(seed_v2_file), name="zema_amharic_standalone_500")
    seed_id = up.dataset_id
    print(f"Uploaded standalone seed v2 -> {seed_id}", flush=True)

    adapt_run = client.datasets.adapt(
        dataset_id=seed_id,
        column_mapping={"prompt": "prompt", "completion": "completion"},
        recipe_specification={
            "recipes": {
                "prompt_rephrase": True,
                "deduplication": True,
                "reasoning_traces": False,
            }
        },
        brand_controls={
            "length": "detailed",
            "hallucination_mitigation": True,
            "blueprint": AMHARIC_BLUEPRINT,
        },
    )
    adapt_id = adapt_run.dataset_id or seed_id
    print(f"Launched Adaptive Data v2 -> dataset_id={adapt_id}, est_credits={adapt_run.estimated_credits_consumed}", flush=True)

    invent_job = client.datasets.invent(
        name="Zema Practical Amharic Q&A v2",
        dataset_prompt=(
            "Practical everyday Q&A assistant covering public health literacy, crop farming, "
            "civic services, study skills, and digital privacy in clear, helpful language."
        ),
        domains=["medical", "agriculture", "governance", "academic_education", "technology"],
        rows=100,
        translate={"languages": ["am"], "sample_rate": 1.0},
    )
    invent_id = invent_job.id
    print(f"Launched Invent v2 -> dataset_id={invent_id}", flush=True)

    # Poll invent first, then adapt
    inv_status = poll_until_done(client, invent_id, "Invent v2", timeout=1800)
    adapt_status = poll_until_done(client, adapt_id, "Adaptive Data v2", timeout=2400)

    report: dict[str, Any] = {
        "iteration_1": {
            "uploaded_dataset_id": "4077382f-6c5f-46a7-83fa-eb434afa59db",
            "adapted_dataset_id": "18034302-f764-46e8-8517-b84b57a985e1",
            "notes": "1500 raw reading-comprehension rows; completion_quality +10.4%, message_quality -15% due to passage wrappers.",
        },
        "adaptive_data": {
            "uploaded_dataset_id": seed_id,
            "adapted_dataset_id": adapt_id,
            "status": adapt_status,
            "adapt_run": safe_serialize(adapt_run),
        },
        "invent_a_dataset": {
            "dataset_id": invent_id,
            "status": inv_status,
            "launch": safe_serialize(invent_job),
        },
    }

    adapted_rows: list[dict[str, Any]] = []
    if adapt_status == "succeeded":
        try:
            client.datasets.wait_for_evaluation(adapt_id, timeout=300)
        except Exception as exc:
            print(f"wait_for_evaluation note: {exc}", flush=True)
        d_adapt = client.datasets.get(adapt_id)
        report["adaptive_data"]["row_count"] = d_adapt.row_count
        report["adaptive_data"]["evaluation_summary"] = safe_serialize(d_adapt.evaluation_summary)
        try:
            report["adaptive_data"]["evaluation_detail"] = safe_serialize(client.datasets.get_evaluation(adapt_id))
        except Exception as exc:
            print(f"get_evaluation note: {exc}", flush=True)
        print("Adaptive Data v2 evaluation_summary:", report["adaptive_data"]["evaluation_summary"], flush=True)

        dl_path = DATA_DIR / "adapted_v2_download.jsonl"
        client.datasets.download(adapt_id, file_format="jsonl").write_to_file(str(dl_path))
        adapted_rows = [
            norm
            for i, raw in enumerate(extract_downloaded_records(dl_path))
            if (norm := normalize_record(raw, "adaption_adaptive_data_v2", i)) is not None
        ]
        write_jsonl(adapted_rows, DATA_DIR / "adapted_train.jsonl")
        print(f"Saved {len(adapted_rows)} adapted v2 rows", flush=True)

    invented_rows: list[dict[str, Any]] = []
    if inv_status == "succeeded":
        d_inv = client.datasets.get(invent_id)
        report["invent_a_dataset"]["row_count"] = d_inv.row_count
        inv_dl_path = DATA_DIR / "invented_v2_download.jsonl"
        client.datasets.download(invent_id, file_format="jsonl").write_to_file(str(inv_dl_path))
        invented_rows = [
            norm
            for i, raw in enumerate(extract_downloaded_records(inv_dl_path))
            if (norm := normalize_record(raw, "adaption_invent_v2", i)) is not None
        ]
        write_jsonl(invented_rows, DATA_DIR / "invented_train.jsonl")
        print(f"Saved {len(invented_rows)} invented v2 rows", flush=True)

    merged_rows = adapted_rows + invented_rows
    write_jsonl(merged_rows, DATA_DIR / "final_train.jsonl")
    report["final_merged_rows"] = len(merged_rows)

    (RESULTS_DIR / "adaption_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved results/adaption_report.json", flush=True)


if __name__ == "__main__":
    main()
