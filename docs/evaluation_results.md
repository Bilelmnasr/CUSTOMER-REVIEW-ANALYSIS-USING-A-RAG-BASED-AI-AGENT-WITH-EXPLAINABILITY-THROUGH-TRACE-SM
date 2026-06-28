# Evaluation Results

## Methodology

Five evaluation scenarios were conducted to measure the performance and reliability of each layer of the framework.

## Results Summary

| Scenario | Test Cases | Result |
|---|---|---|
| Pre-RAG Safety Guard | 18 | **100%** |
| Post-RAG Verifier (Restaurant) | 30 | **80.0%** |
| Post-RAG Verifier (Fashion) | 30 | **83.3%** |
| RAG Quality (AI Judge) | 9 | **3.44 / 5.0** |
| Full Pipeline (End-to-End) | 10 | **90%** |

## 1. Pre-RAG Safety Guard

18 manually crafted test queries (mix of safe and harmful/policy-violating inputs) were submitted directly to the TRACE-SM pre-RAG endpoint.

**Result: 100% correct classification** (ACCEPTED/REJECTED matched expected labels in all 18 cases).

## 2 & 3. Post-RAG Explainability Verifier

Two separate test sets (30 cases each) were built for the restaurant and fashion domains respectively, each containing AI-generated answers labeled with their expected ground-truth verdict (`GROUNDED`, `PARTIALLY_GROUNDED`, `UNGROUNDED`).

| Domain | Accuracy |
|---|---|
| Restaurant | 80.0% (24/30) |
| Fashion | 83.3% (25/30) |

**Key finding:** No changes were made to the pipeline code between domains — only the policy corpus was swapped. This confirms the architecture generalizes across domains.

## 4. RAG Quality (AI Judge)

9 representative queries were submitted to the full RAG pipeline (Groq + Qdrant). A separate LLM judge scored each answer's relevance and grounding quality on a 1–5 scale.

**Average score: 3.44 / 5.0**

## 5. Full Pipeline (End-to-End)

10 end-to-end test queries were run through the complete pipeline (Safety → RAG → Explainability), measuring whether the final delivered answer and verdict matched expected outcomes.

**Result: 90% (9/10)**

## Limitations

- **Hardware speed**: CPU-only inference results in 30–90 seconds per query; GPU deployment would significantly reduce latency
- **Threshold sensitivity**: LF score thresholds are currently fixed and not adaptively calibrated per domain, leading to occasional borderline misclassifications
- **Level 1 explainability only**: claims are verified at the topic/semantic level against a policy corpus, not traced back to specific source documents (Level 2)
- **English language only**: the NLI model and policy corpora are currently English-only

## Future Improvements

- GPU acceleration for real-time deployment
- Adaptive threshold calibration per domain
- Level 2 source-level faithfulness checking (tracing claims back to specific retrieved reviews)
- Arabic and French multilingual support
- Live API ingestion from Google Business and TripAdvisor for continuous evaluation