# Dataset Evaluation Report (Before vs. After Adaption)

## Adaption Platform Evaluation Summary
- **Adaptive Data (`18034302-f764-46e8-8517-b84b57a985e1`):** Grade `C` -> `C` | Score `6.0` -> `5.5` (Overall `-8.3%`; completion quality `+10.4%` from `4.73` to `5.22`)
- **Invent a Dataset (`05c77dd6-ce78-4201-9511-4390ee3b11af`):** Grade `B` | Score `7.6` (Average completion quality `8.4/10`, median `9/10`, DCScore diversity `75.23`)

## Corpus Quality Metrics
| Metric | Before (Seed) | After (Adaption) | Delta |
|---|---:|---:|---:|
| Row count | 1500 | 1795 | +295 |
| Valid instruction/response rate | 1.0 | 1.0 | 0.0 |
| Context-leakage prompt rate (lower is better) | 0.1673 | 0.0 | -0.1673 |
| Exact duplicate rate (lower is better) | 0.0 | 0.0 | 0.0 |
| Near-duplicate prompt rate (lower is better) | 0.95 | 0.032 | -0.918 |
| Mean completion chars | 32.63 | 1233.34 | +1200.71 |
| Mean completion words | 6.78 | 231.55 | +224.77 |
| Explanatory answer rate (>= 8 words) | 0.2553 | 1.0 | +0.7447 |
| Short extractive stub rate (<= 3 words, lower is better) | 0.0 | 0.0 | 0.0 |
| Ethiopic script purity rate | 0.998 | 0.9994 | +0.0014 |
| Completion vocabulary size | 2648 | 70917 | +68269 |
| Completion entropy (bits) | 7.166 | 13.1 | +5.934 |

## Held-Out Benchmark Retrieval Quality (`eval_holdout.jsonl`)
| Metric | Before (Seed) | After (Adaption) |
|---|---:|---:|
| holdout_count | 200 | 200 |
| mean_top1_question_similarity | 0.2902 | 0.4813 |
| coverage_at_sim_0_25 | 0.595 | 0.905 |
| mean_retrieved_answer_words | 7.22 | 210.42 |
| mean_gold_token_overlap | 0.3303 | 0.3238 |
