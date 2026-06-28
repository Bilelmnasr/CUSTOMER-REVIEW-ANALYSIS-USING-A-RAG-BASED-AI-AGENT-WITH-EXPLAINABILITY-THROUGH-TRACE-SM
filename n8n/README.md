# n8n Workflows

This folder contains the exported n8n workflows used in this project.

## Workflows

| File | Description |
|---|---|
| [`rag_pipeline.json`](workflows/rag_pipeline.json) | Full end-to-end pipeline — TRACE-SM pre-RAG safety, RAG retrieval and generation (Groq + Qdrant), TRACE-SM post-RAG explainability |
| [`data_ingestion_restaurant.json`](workflows/data_ingestion_restaurant.json) | Embeds restaurant reviews into Qdrant |
| [`data_ingestion_fashion.json`](workflows/data_ingestion_fashion.json) | Embeds fashion reviews into Qdrant |
| [`test_rag_response.json`](workflows/test_rag_response.json) | Extracts the RAG pipeline from the main pipeline and evaluates it using Gemini as an LLM judge, scoring quality from 0 to 5 |

## How to import

1. Open your n8n instance
2. Go to **Workflows** → click **Import from File** (or drag-and-drop the `.json`)
3. After import, reconfigure these credentials manually (not included for security):
   - Groq API key
   - Qdrant connection (URL + API key if applicable)
   - Gemini API key (for `test_rag_response.json`)
   - FastAPI base URL (TRACE-SM endpoints)

## Required credentials (not included)

Create these in n8n's Credentials manager before activating the workflows:

| Credential Type | Used By |
|---|---|
| Groq API | AI Agent node in `rag_pipeline.json` |
| Qdrant API | Qdrant Vector Store node in `rag_pipeline.json`, `data_ingestion_restaurant.json`, `data_ingestion_fashion.json` |
| Gemini API | LLM judge node in `test_rag_response.json` |
| HTTP Header Auth / Base URL | TRACE-SM FastAPI HTTP Request nodes in `rag_pipeline.json` |

## Workflow Diagram

![Main RAG Pipeline](../screenshots/request_accepted_trace_sm_pre_rag.png)