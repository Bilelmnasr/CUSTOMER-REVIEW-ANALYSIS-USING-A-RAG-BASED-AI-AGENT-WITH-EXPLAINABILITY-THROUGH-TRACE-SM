# TRACE-SM — Testable Reasoning and Accountability for Content Evaluation in Social Media

## Purpose

TRACE-SM is a four-layer NLI-based pipeline used in two distinct configurations within this project:

1. **Pre-RAG mode** — input safety check (is this query safe to process?)
2. **Post-RAG mode** — output explainability check (is this answer grounded in real evidence?)

Both modes share the same architecture; only the domain policy corpus and scoring thresholds differ.

## Pipeline Layers

### Layer 1 — Claim Decomposition

The input text (either the user query or the generated AI answer) is broken into atomic, independently verifiable claims using Llama-3.

**Example:**
> Input: "The waiter was rude and the food took 40 minutes to arrive."
> Claims:
> - "The waiter was rude."
> - "The food took 40 minutes to arrive."

### Layer 2 — NLI Evidence Linkage

Each claim is evaluated against a domain-specific policy corpus using DeBERTa-v3-large (Natural Language Inference model). Each claim receives one of three labels:

| Label | Meaning |
|---|---|
| `ENTAILMENT` | The claim is supported by the policy corpus |
| `NEUTRAL` | No clear relationship |
| `CONTRADICTION` | The claim conflicts with the policy corpus |

### Layer 3 — Linkage Fidelity (LF) Score

The per-claim NLI labels are aggregated into a single score using weighted scoring logic (entailment increases the score, contradiction decreases it, neutral has minimal impact).

### Layer 4 — Decision + Explanation Card

The final LF score is mapped to a decision using calibrated thresholds:

| LF Score Range | Decision |
|---|---|
| High | `GROUNDED` |
| Medium | `PARTIALLY_GROUNDED` |
| Low | `UNGROUNDED` |

The output includes a full **Explanation Card**: each individual claim, its NLI label, and the overall verdict — giving the end user full transparency into *why* a decision was made, not just the decision itself.

## Pre-RAG vs Post-RAG Configuration

| Aspect | Pre-RAG (Safety) | Post-RAG (Explainability) |
|---|---|---|
| Input | User query | Generated AI answer |
| Policy corpus | Safety/harm policy rules | Domain-specific factual review knowledge |
| Possible outcomes | `ACCEPTED` / `REJECTED` | `GROUNDED` / `PARTIALLY_GROUNDED` / `UNGROUNDED` |
| Goal | Prevent harmful queries from reaching the AI | Verify the AI's answer is evidence-based |

## Why a Custom Pipeline Instead of Off-the-Shelf Moderation

Standard content moderation APIs detect toxicity/profanity but do not verify **factual grounding** against a specific domain corpus, nor do they provide claim-level explainability. TRACE-SM was designed specifically to:
- Generalize across domains (validated on restaurant + fashion reviews with zero code changes)
- Provide transparent, auditable decisions rather than a black-box score
- Operate as a reusable two-mode safety/explainability layer within the same pipeline

## Files

- `trace_sm/trace_sm_generic.py` — base implementation
- `trace_sm/trace_sm_restaurant.py` — restaurant domain policy corpus
- `trace_sm/trace_sm_fashion.py` — fashion domain policy corpus