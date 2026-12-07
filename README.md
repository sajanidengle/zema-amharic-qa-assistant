---
**Live Assistant Demo:** https://zema-amharic-app-assistant-hrcr9qsgjvoehwfmghwrnm.streamlit.app/
title: Zema Amharic Q&A Assistant
emoji: 💬
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: 1.44.0
app_file: app.py
pinned: false
license: mit
---

# Zema — Amharic Question-Answering Assistant (Adaption Dataset Challenge)

## 1. Use Case & Target Users
**Zema** is an instruction-tuned **Amharic Question-Answering Assistant** built for Amharic speakers (~57M+ speakers globally, writing in Ge'ez/Ethiopic script `am`). Amharic is severely underrepresented in open instruction-tuning corpora, and existing public QA datasets are predominantly short extractive reading-comprehension spans tied to pasted Wikipedia passages rather than helpful, standalone assistant responses.

**Who it is for:**
- Everyday Amharic speakers seeking clear, self-contained explanations in natural Ethiopic script across general knowledge, Ethiopian history/geography, digital banking safety, personal finance, family guidance, and practical everyday topics.
- Developers and researchers building accessible Amharic AI assistants who need clean, permissively licensed instruction/response training data.

---

## 2. Seed Data Source & License
- **Seed dataset:** [`Henok/amharic-qa`](https://huggingface.co/datasets/Henok/amharic-qa) (derived from **AmQA**: *Amharic Question Answering Dataset* by Tilahun Abedissa, Ricardo Usbeck, and Yaregal Assabie — [repo](https://github.com/semantic-systems/amharic-qa), [paper `arXiv:2303.03290`](https://arxiv.org/abs/2303.03290))
- **License:** **MIT** (see [`LICENSE`](LICENSE) — permissive license explicitly permitting reuse, modification, and adaptation with attribution)
- **Splits prepared:**
  - `data/seed_train.jsonl`: **1,500** training rows (`inputs` / `targets` normalized to `prompt` / `completion`)
  - `data/eval_holdout.jsonl`: **200** held-out evaluation rows from `dev`/`test` splits (strictly excluded from adaptation)
- **Safety & Privacy:** All seed rows are public Wikipedia-derived QA and all invented rows are synthetic general-knowledge / practical-literacy instructions—no personal, confidential, or unsafe content.

---

## 3. How We Used Adaption
We used **both** Adaption data creation/improvement workflows (`adaption==0.20.0`), with all outputs and metadata recorded in [`results/adaption_report.json`](results/adaption_report.json):

1. **Adaptive Data (`18034302-f764-46e8-8517-b84b57a985e1`, from uploaded seed `4077382f-6c5f-46a7-83fa-eb434afa59db`)**
   - Uploaded 1,500 seed rows (`zema_amharic_seed_1500`).
   - Ran `client.datasets.adapt(...)` with `prompt_rephrase=True`, `deduplication=True`, `length="detailed"`, `hallucination_mitigation=True`, and a custom **Blueprint** instructing Zema to turn terse extractive answers into clear, self-contained, accurate Amharic explanations in Ethiopic script.
   - **Key finding & iteration:** Adaption expanded brief 6–7 word template answers (`"ከጥያቄው አንጻር ትክክለኛው መልስ 229 ቢሊየን ነው።"`) into rich ~216-word fluent Amharic explanations (`+10.4%` completion quality gain on Adaption's rubric). However, because raw `Henok/amharic-qa` prompts bundled long Wikipedia reading-comprehension passages, Adaption's prompt rephraser wrapped passages in `<አውድ>` tags, lowering Adaption's `message_quality` score (`-15%`). To solve this in [`scripts/build_final_dataset.py`](scripts/build_final_dataset.py), we extracted clean standalone Amharic questions (zero context leakage) paired with Adaption's `enhanced_completion`, and deduplicated to **1,496** unique Q&A rows (`data/adapted_train.jsonl`). We also prepared a standalone 500-row upload (`b12aca7a-404c-4401-8101-90271646e54e`).

2. **Invent a Dataset (`05c77dd6-ce78-4201-9511-4390ee3b11af`, 300 rows)**
   - Ran `client.datasets.invent(...)` (`Zema Amharic Practical Q&A`) to synthesize **300** practical everyday Amharic Q&A pairs covering topics missing from Wikipedia reading comprehension: mobile banking safety, phishing detection, personal budgeting/savings, health & family guidance, civic literacy, and digital skills.
   - Achieved **Grade `B`** (`7.6` overall score, **`8.4/10`** average completion quality, median **`9/10`**, DCScore diversity **`75.23`**).
   - Merged **1,496** adapted rows + **299** deduplicated invented rows into [`data/final_train.jsonl`](data/final_train.jsonl) (**1,795 rows** total).

3. **AutoScientist (Optional)**
   - Optional fine-tuning support is wired into [`scripts/run_adaption.py`](scripts/run_adaption.py) via `--train-autoscientist` (`Qwen/Qwen3.5-4B` / `google/gemma-3-4b-pt` etc.). For this submission we focused on dataset creation, adaptation, and before/after evaluation without running paid AutoScientist training.

---

## 4. Before vs. After Evaluation Results

### Adaption Platform Evaluation (`evaluation_summary` & `get_evaluation`)
- **Adaptive Data (`18034302-f764-46e8-8517-b84b57a985e1`):**
  - Grade: `C` -> `C` (`6.0` -> `5.5`, `-8.3%` overall due to passage-wrapper prompt penalty `-15%`)
  - **Completion quality:** `4.73` -> **`5.22`** (**`+10.4%`** gain; max `9` -> `10`)
- **Invent a Dataset (`05c77dd6-ce78-4201-9511-4390ee3b11af`):**
  - Grade: **`B`** | Overall score: **`7.6`** | Average completion quality: **`8.4/10`** (median **`9/10`**) | Diversity DCScore: **`75.23`**

### Corpus & Held-Out Benchmark Comparison ([`results/evaluation_comparison.md`](results/evaluation_comparison.md))

| Metric | Before (Seed) | After (Adaption Final) | Delta |
|---|---:|---:|---:|
| Row count | 1,500 | **1,795** | +295 |
| Valid instruction/response rate | 1.0000 | **1.0000** | 0.0000 |
| Context-leakage prompt rate (lower is better) | 0.1673 | **0.0000** | -0.1673 |
| Near-duplicate prompt rate (lower is better) | 0.9500 | **0.0320** | -0.9180 |
| Mean completion chars | 32.63 | **1,233.34** | +1,200.71 |
| Mean completion words | 6.78 | **231.55** | +224.77 |
| Explanatory answer rate (`>= 8` words) | 0.2553 | **1.0000** | +0.7447 |
| Ethiopic script purity rate | 0.9980 | **0.9994** | +0.0014 |
| Completion vocabulary size | 2,648 | **70,917** | +68,269 |
| Completion entropy (bits) | 7.166 | **13.100** | +5.934 |

**Held-out benchmark retrieval (`data/eval_holdout.jsonl`, 200 unseen questions):**
- Mean top-1 question similarity: `0.2902` -> **`0.4813`** (`+65.9%` relative improvement)
- Coverage at similarity `>= 0.25`: `59.5%` -> **`90.5%`** (`+31.0` percentage points)
- Mean retrieved answer length: `7.22` words -> **`210.42` words**

---

## 5. Assistant Demo & Reproducibility

### Install & Run Demo
```bash
pip install -r requirements.txt
streamlit run app.py
```
Or run the CLI comparison:
```bash
python scripts/cli_demo.py "በ2010 ዓመታዊ የታክስ ገቢ ስንት ብር ነበር?"
python scripts/cli_demo.py "ፊሺንግ (Phishing) ወይም አታላይ መልእክቶች እንዴት ነው የሚለዩት?"
```

### Reproduce Full Pipeline
```bash
# 1. Fetch MIT-licensed Henok/amharic-qa seed & holdout
python scripts/prepare_seed.py

# 2. Run Adaptive Data + Invent a Dataset (requires ADAPTION_API_KEY)
python scripts/run_adaption.py

# 3. Build clean standalone + invented corpus & evaluate Before vs. After
python scripts/build_final_dataset.py
python scripts/evaluate_dataset.py
```

---

## 6. Limitations
- **Factual verification in synthetic expansions:** While Adaption expanded short Wikipedia answers into rich explanations grounded in the source passages, synthetic background details should still be native-speaker reviewed before deployment in high-stakes medical, legal, or financial settings.
- **No fine-tuned checkpoint evaluated yet:** Because AutoScientist training was skipped (optional), the demo evaluates dataset retrieval/grounding quality rather than an AutoScientist-trained LLM checkpoint's generative perplexity or human preference win rate.
- **Residual reading-comprehension framing in seed questions:** A small fraction of seed questions reference entities specific to their original Wikipedia articles; `Invent a Dataset` helps balance the assistant toward standalone everyday queries.

---

## 7. Team Members
- **Team Name:** marvel
- **Member:** Sajani Dengle (`dengle.sajani@gmail.com`)
