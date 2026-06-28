# Customer Review Analysis Using a RAG-Based AI Agent with Explainability Through TRACE-SM

> Final Year Project — Master's in Data Science and Engineering, FSEG Sfax
> Mention Très Bien (16.5/20) — May 2026
> Internship at MarQenti Digital Agency, Sfax

## Overview

A three-layer AI framework that gives non-technical business users reliable, grounded, and explainable answers from their customer review data — while protecting against harmful inputs.

The system combines:
- **Safety Layer** — TRACE-SM pre-RAG guard blocks harmful queries before they reach the AI
- **Intelligence Layer** — RAG-based AI Agent retrieves real reviews and generates grounded answers
- **Explainability Layer** — TRACE-SM post-RAG verifier checks every claim and returns a trust verdict

## Demo

![n8n workflow execution](screenshots/request_accepted_trace_sm_pre_rag.png)

| Decision | Example |
|---|---|
| GROUNDED | ![Grounded](screenshots/decision_grounded_result.png) |
| PARTIALLY_GROUNDED | ![Partially grounded](screenshots/partially_grounded_decision.png) |
| UNGROUNDED | ![Ungrounded](screenshots/ungrounded_decision.png) |

## Architecture

Full details: [docs/architecture.md](docs/architecture.md)

## TRACE-SM

TRACE-SM (Testable Reasoning and Accountability for Content Evaluation in Social Media) is a four-layer pipeline used in two configurations — pre-RAG safety and post-RAG explainability:

1. **Claim Decomposition** — Llama-3 breaks text into atomic claims
2. **NLI Evidence Linkage** — DeBERTa-v3-large evaluates each claim against a domain policy corpus
3. **Linkage Fidelity Score** — aggregates labels into a single trust score
4. **Decision + Explanation Card** — maps the score to GROUNDED / PARTIALLY_GROUNDED / UNGROUNDED

Full technical breakdown: [docs/trace_sm.md](docs/trace_sm.md)

## Tech Stack

| Component | Tool |
|---|---|
| Workflow Orchestration | n8n |
| Vector Database | Qdrant |
| Local LLM & Embeddings | Ollama (Llama-3-8B) |
| Chat Model | Groq (Llama-3.3-70B) |
| NLI Model | DeBERTa-v3-large |
| API Server | FastAPI |
| Deployment | Docker |

## Evaluation Results

| Scenario | Test Cases | Result |
|---|---|---|
| Pre-RAG Safety Guard | 18 | **100%** |
| Post-RAG Verifier (Restaurant) | 30 | **80.0%** |
| Post-RAG Verifier (Fashion) | 30 | **83.3%** |
| RAG Quality (AI Judge) | 9 | **3.44 / 5.0** |
| Full Pipeline (End-to-End) | 10 | **90%** |

Full results and analysis: [docs/evaluation_results.md](docs/evaluation_results.md)

## Key Finding — Generalizability

The same TRACE-SM pipeline was deployed on two structurally different domains — European restaurant reviews (1,502 reviews) and women's fashion e-commerce reviews (23,486 reviews) — with **zero changes to the pipeline code**. Only the domain-specific policy corpus was modified.

## Project Structure

trace_sm/        → TRACE-SM pipeline implementations (generic, restaurant, fashion)

api/             → FastAPI server exposing the /moderate endpoint

n8n/workflows/   → Exported n8n workflows (safety, RAG, explainability, ingestion)

evaluation/      → Test sets and evaluation scripts/results

docs/            → Detailed architecture, TRACE-SM, and evaluation documentation

screenshots/     → Visual proof of n8n executions and sample outputs

## Setup

### Prerequisites
- Docker Desktop
- n8n (self-hosted)
- Python 3.10+

### Installation

```bash
git clone https://github.com/Bilelmnasr/CUSTOMER-REVIEW-ANALYSIS-USING-A-RAG-BASED-AI-AGENT-WITH-EXPLAINABILITY-THROUGH-TRACE-SM.git
cd CUSTOMER-REVIEW-ANALYSIS-USING-A-RAG-BASED-AI-AGENT-WITH-EXPLAINABILITY-THROUGH-TRACE-SM
pip install -r requirements.txt
```

### Running the FastAPI server

```bash
cd api
uvicorn fastapi_server:app --reload --port 8000
```

### Importing the n8n workflows

See [n8n/README.md](n8n/README.md) for full import instructions and required credentials.

## Limitations

- CPU-only inference: 30–90 seconds per query
- Threshold sensitivity in boundary LF scores
- Level 1 explainability (topic-level, not source-level)
- English language only

Full discussion: [docs/evaluation_results.md](docs/evaluation_results.md)

## Future Work

- GPU acceleration for real-time deployment
- Adaptive threshold calibration
- Level 2 source-level faithfulness checking
- Arabic and French multilingual support
- Live API ingestion from Google Business and TripAdvisor

## Author

**Bilel Mnassri**
Master's in Data Science and Engineering — FSEG Sfax
[LinkedIn](https://linkedin.com/in/mnasri-bilel-30b26b285) · mnasrib06@gmail.com

## Supervisor

Mrs. Imen Jdey — Academic Supervisor, FSEG Sfax , Associate  Professor of computer science at the Ministry of Higher Education.IEEE Senior member, Member of REGIM Lab.: REsearch Groups in Intelligent Machines
[LinkedIn](https://www.linkedin.com/in/im%C4%9Bn-jdey-2886a324/) · imen.jdey@fsegs.usf.tn

## Acknowledgements

This project was carried out as part of an internship at **MarQenti**, a digital agency based in Sfax, Tunisia.

## License

This project is for academic purposes. See [LICENSE](LICENSE) for details.