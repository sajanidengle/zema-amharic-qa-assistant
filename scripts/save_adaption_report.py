"""Fetch live Adaption dataset metadata and evaluation reports into results/adaption_report.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from adaption import Adaption

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"

ADAPT_ID = "18034302-f764-46e8-8517-b84b57a985e1"
INVENT_ID = "05c77dd6-ce78-4201-9511-4390ee3b11af"
INVENT_V2_ID = "b55fdc96-e121-4217-89ce-7da66995c9c7"


def dump_model(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return str(obj)


def main() -> None:
    client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    d_adapt = client.datasets.get(ADAPT_ID)
    e_adapt = client.datasets.get_evaluation(ADAPT_ID)
    d_inv = client.datasets.get(INVENT_ID)
    e_inv = client.datasets.get_evaluation(INVENT_ID)
    d_inv2 = client.datasets.get(INVENT_V2_ID)

    report = {
        "adaptive_data": {
            "uploaded_dataset_id": "4077382f-6c5f-46a7-83fa-eb434afa59db",
            "adapted_dataset_id": ADAPT_ID,
            "dataset": dump_model(d_adapt),
            "evaluation_summary": dump_model(d_adapt.evaluation_summary),
            "evaluation_detail": dump_model(e_adapt),
        },
        "invent_a_dataset": {
            "dataset_id": INVENT_ID,
            "dataset": dump_model(d_inv),
            "evaluation_summary": dump_model(d_inv.evaluation_summary),
            "evaluation_detail": dump_model(e_inv),
        },
        "invent_a_dataset_v2": {
            "dataset_id": INVENT_V2_ID,
            "dataset": dump_model(d_inv2),
        },
    }
    out = RESULTS_DIR / "adaption_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote live Adaption report to {out}")


if __name__ == "__main__":
    main()
