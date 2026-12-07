"""Zema — Interactive Amharic Q&A Assistant & Before/After Dataset Explorer.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

SAMPLE_QUESTIONS = [
    "በ2010 ዓመታዊ የታክስ ገቢ ስንት ብር ነበር?",
    "ፊሺንግ (Phishing) ወይም አታላይ መልእክቶች እንዴት ነው የሚለዩት?",
    "የግዢ ክፍያዎችን ለወደፊት ቀን በሞባይል አፕሊኬሽን እንዴት በደህንነት ማስቀመጥ ይቻላል?",
    "ብሪታንያ የጎርጎራዊ ዘመን አቆጣጠርን የተቀበለችው በስንት ዓመተ ምህረት ነበር?",
]


@st.cache_data
def load_jsonl(path_str: str) -> list[dict[str, Any]]:
    path = Path(path_str)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@st.cache_resource
def build_retriever(corpus_key: str, records: list[dict[str, Any]]) -> tuple[TfidfVectorizer, Any] | None:
    if not records:
        return None
    prompts = [str(r.get("prompt", "")) for r in records]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vec.fit_transform(prompts)
    return vec, matrix


def retrieve_top_k(
    query: str, records: list[dict[str, Any]], retriever: tuple[TfidfVectorizer, Any] | None, k: int = 3
) -> list[tuple[float, dict[str, Any]]]:
    if not retriever or not records or not query.strip():
        return []
    vec, matrix = retriever
    q_vec = vec.transform([query])
    sims = cosine_similarity(q_vec, matrix).flatten()
    top_indices = sims.argsort()[::-1][:k]
    return [(float(sims[i]), records[i]) for i in top_indices]


def main() -> None:
    st.set_page_config(page_title="Zema | Amharic Q&A Assistant", page_icon="💬", layout="wide")
    st.title("Zema — Amharic Q&A Assistant (Adaption Dataset Challenge)")
    st.caption(
        "Underserved-language instruction-tuning project starting from MIT-licensed "
        "`Henok/amharic-qa`, improved with Adaption Adaptive Data & Invent a Dataset."
    )

    seed_rows = load_jsonl(str(DATA_DIR / "seed_train.jsonl"))
    adapted_rows = load_jsonl(str(DATA_DIR / "final_train.jsonl"))
    eval_path = RESULTS_DIR / "evaluation_comparison.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

    tab_chat, tab_eval, tab_data = st.tabs(
        ["Assistant Demo (Before vs. After)", "Evaluation Results", "Dataset Explorer & License"]
    )

    with tab_chat:
        col_left, col_right = st.columns([2, 1])
        with col_right:
            st.subheader("Knowledge / Dataset Mode")
            mode = st.radio(
                "Compare assistant responses backed by:",
                options=["After (Adaption-Improved)", "Before (Raw Seed)", "Side-by-Side Comparison"],
                index=2 if adapted_rows else 1,
            )
            st.markdown("**Try a sample Amharic question:**")
            for idx, sq in enumerate(SAMPLE_QUESTIONS):
                if st.button(sq, key=f"sample_{idx}"):
                    st.session_state["query_input"] = sq

        with col_left:
            query = st.text_input(
                "Ask a question in Amharic (ጥያቄዎን በአማርኛ ይጻፉ):",
                key="query_input",
                placeholder="ለምሳሌ፡ የኢትዮጵያ ዋና ከተማ ማን ናት?",
            )

            if query.strip():
                seed_ret = build_retriever("seed", seed_rows)
                adapt_ret = build_retriever("adapted", adapted_rows)

                if mode == "Before (Raw Seed)" or (mode == "Side-by-Side Comparison" and not adapted_rows):
                    matches = retrieve_top_k(query, seed_rows, seed_ret, k=3)
                    st.markdown("### Response (Before — Raw Seed)")
                    if matches:
                        score, best = matches[0]
                        st.info(best["completion"])
                        st.caption(f"Closest seed prompt (sim={score:.3f}): {best['prompt']}")
                    else:
                        st.warning("Seed dataset not loaded yet. Run `scripts/prepare_seed.py` first.")

                elif mode == "After (Adaption-Improved)":
                    if not adapted_rows:
                        st.warning("Adapted dataset not found yet (`data/final_train.jsonl`). Run `scripts/run_adaption.py`.")
                    else:
                        matches = retrieve_top_k(query, adapted_rows, adapt_ret, k=3)
                        st.markdown("### Response (After — Adaption-Improved)")
                        score, best = matches[0]
                        st.success(best["completion"])
                        st.caption(
                            f"Origin: `{best.get('origin', 'adaption')}` | "
                            f"Closest prompt (sim={score:.3f}): {best['prompt']}"
                        )

                else:  # Side-by-Side Comparison
                    c1, c2 = st.columns(2)
                    seed_matches = retrieve_top_k(query, seed_rows, seed_ret, k=1)
                    adapt_matches = retrieve_top_k(query, adapted_rows, adapt_ret, k=1)
                    with c1:
                        st.markdown("#### Before (Raw Seed)")
                        if seed_matches:
                            s_score, s_best = seed_matches[0]
                            st.info(s_best["completion"])
                            st.caption(f"Sim={s_score:.3f} | Words={len(s_best['completion'].split())}")
                    with c2:
                        st.markdown("#### After (Adaption-Improved)")
                        if adapt_matches:
                            a_score, a_best = adapt_matches[0]
                            st.success(a_best["completion"])
                            st.caption(
                                f"Origin={a_best.get('origin')} | Sim={a_score:.3f} | "
                                f"Words={len(a_best['completion'].split())}"
                            )

    with tab_eval:
        st.subheader("Before vs. After Dataset Evaluation")
        if not eval_data:
            st.info("Run `python scripts/evaluate_dataset.py` to generate evaluation metrics.")
        else:
            adaption_rep = eval_data.get("adaption_report") or {}
            eval_summary = (adaption_rep.get("adaptive_data") or {}).get("evaluation_summary")
            if eval_summary:
                m1, m2, m3 = st.columns(3)
                m1.metric("Adaption Grade", f"{eval_summary.get('grade_before')} -> {eval_summary.get('grade_after')}")
                m2.metric("Adaption Score", f"{eval_summary.get('score_before')} -> {eval_summary.get('score_after')}")
                m3.metric("Improvement", f"+{eval_summary.get('improvement_percent')}%")

            before = eval_data.get("before") or {}
            after = eval_data.get("after")
            rows = []
            for key, val in before.items():
                if key == "label":
                    continue
                row = {"Metric": key, "Before (Seed)": val}
                if after:
                    row["After (Adaption)"] = after.get(key)
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with tab_data:
        st.subheader("Seed Data Provenance & Samples")
        st.markdown(
            "- **Seed Dataset:** `Henok/amharic-qa` (derived from AmQA)\n"
            "- **License:** MIT\n"
            "- **Format:** Instruction-tuning JSONL (`prompt`, `completion`)\n"
            "- **Seed rows loaded:** "
            f"{len(seed_rows)} | **Adaption-improved rows loaded:** {len(adapted_rows)}"
        )
        if seed_rows:
            st.markdown("**Sample Seed Rows (Before)**")
            st.dataframe(pd.DataFrame(seed_rows[:10])[["prompt", "completion"]], use_container_width=True)
        if adapted_rows:
            st.markdown("**Sample Adaption Rows (After)**")
            st.dataframe(
                pd.DataFrame(adapted_rows[:10])[["origin", "prompt", "completion"]],
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
