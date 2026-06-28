# System Architecture

## Overview

The framework is composed of three sequential layers, orchestrated entirely inside n8n, with a FastAPI backend serving the TRACE-SM model logic.

User Query

│

▼

┌─────────────────────────────┐

│ Layer 1 — Safety             │

│ TRACE-SM Pre-RAG Guard       │

│ (FastAPI /moderate endpoint) │

└─────────────────────────────┘

│ ACCEPTED

▼

┌─────────────────────────────┐

│ Layer 2 — Intelligence       │

│ AI Agent (Groq Llama-3.3-70B)│

│ + Qdrant Vector Retrieval    │

└─────────────────────────────┘

│

▼

┌─────────────────────────────┐

│ Layer 3 — Explainability     │

│ TRACE-SM Post-RAG Verifier   │

│ (FastAPI /moderate endpoint) │

└─────────────────────────────┘

│

▼

Answer + Trust Level + Claim-level Explanation Card

## Layer 1 — Safety (Pre-RAG)

Every incoming query is sent to TRACE-SM's pre-RAG safety check before reaching the AI Agent. This layer evaluates the query against a domain-specific safety policy corpus, returning:
- `ACCEPTED` → passed to Layer 2
- `REJECTED` → returned to the user immediately with a rejection message, no AI generation occurs

## Layer 2 — Intelligence (RAG)

The accepted query is processed by an AI Agent (n8n node) that:
1. Embeds the query (via Ollama, Llama-3-8B-based embeddings)
2. Retrieves the top-k most relevant reviews from Qdrant
3. Sends the query + retrieved context to Groq (Llama-3.3-70B) for response generation

## Layer 3 — Explainability (Post-RAG)

The generated answer is sent to TRACE-SM's post-RAG explainability check, which:
1. Decomposes the answer into atomic claims (Llama-3)
2. Evaluates each claim against the domain policy corpus using DeBERTa-v3-large NLI
3. Computes a Linkage Fidelity (LF) score
4. Returns one of three verdicts: `GROUNDED`, `PARTIALLY_GROUNDED`, or `UNGROUNDED`

See [trace_sm.md](trace_sm.md) for full technical detail on this layer.

## Data Flow Summary

| Step | Component | Action |
|---|---|---|
| 1 | n8n Trigger | Receives user query |
| 2 | FastAPI | TRACE-SM pre-RAG check |
| 3 | n8n AI Agent | Embed → Retrieve (Qdrant) → Generate (Groq) |
| 4 | FastAPI | TRACE-SM post-RAG check |
| 5 | n8n | Format final response with trust verdict |

## Deployment

All components are containerized via Docker:
- n8n (workflow engine)
- Qdrant (vector database)
- FastAPI (TRACE-SM model server)
- Ollama (local embedding + claim decomposition model)

Groq is the only external API dependency (used for the main response-generation LLM call).