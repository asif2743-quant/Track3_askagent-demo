# AskAgent — Citizen Services Guide (Track 3)

Agentic RAG assistant for Pakistani citizen services:
passports, CNIC/NADRA, driving licences, and FBR tax filing.

## Quick start

1. Create and activate a virtual environment.
2. Run `python setup_project.py`.
3. `pip install -r requirements.txt`
4. `cp .env.example .env` and paste your free Groq key.
5. Run `python scripts/stage0_check_env.py`.
6. Open `notebooks/Stage0_Setup_and_Environment.ipynb` and run all cells.

## Stages

| Stage | Notebook | What it builds |
|---|---|---|
| 0 | Stage0_Setup_and_Environment | tree, config, Groq connection |
| 1 | Stage1_Data_Collection | 36-document corpus + metadata |
| 2 | Stage2_Chunking_Embedding_Index | chunks, MiniLM embeddings, FAISS index |
| 3 | Stage3_Tools | fee calculator + processing-date calculator |
| 4 | Stage4_RAG_Pipeline | baseline RAG with citations |
| 5 | Stage5_LangGraph_Agents | router, retrieval, tool, answer, verifier |
| 6 | Stage6_CRAG_Extension | Corrective RAG paper extension |
| 7 | Stage7_Test_Set | 30 questions incl. 8 tool + 4 unanswerable |
| 8 | Stage8_Evaluation | V1 vs V2 vs V3 metrics |
| 9 | Stage9_Plots_and_Report_Assets | bar charts + tables for report |

## Models

- Generation: `llama-3.3-70b-versatile` (Groq, 128K context, tool calling)
- Fast tasks: `llama-3.1-8b-instant`
- Embeddings: `all-MiniLM-L6-v2` (384-dim, local)

## Rules followed

- No API keys in code.
- Only free resources (Groq free tier, local embeddings, local FAISS).
- Corpus documents keep title, source URL, and date.
- Answers cite `[1]`, `[2]`, ... and refuse when context is insufficient.
