# FahMai RAG — Hybrid Retrieval Pipeline

A Retrieval-Augmented Generation (RAG) system for the FahMai electronics store Q&A competition. Answers multiple-choice questions about products using a hybrid search pipeline over a Thai-language knowledge base.

## Pipeline Overview

```
Question → Query Rewrite → Dense + BM25 Retrieval → RRF Fusion → LLM → Answer
```

1. **Query Rewrite** — strips filler words, pronouns, and polite particles; preserves brand/model names
2. **Dense Retrieval** — BGE-M3 embeddings via ThaiLLM API
3. **BM25 Retrieval** — keyword-based search with PyThaiNLP tokenization
4. **Hybrid RRF** — Reciprocal Rank Fusion combines both retrieval results
5. **LLM Answer** — Pathumma model via ThaiLLM API, answers from retrieved context only

## Setup

1. Clone the repo and install dependencies:
   ```bash
   uv sync
   ```

2. Create a `.env` file with your API keys:
   ```env
   THAILLM_API_KEY=your_key
   THAILLM_BASE_URL=your_url
   BGEM3_BASE_URL=your_url
   BGE_M3_API_KEY=your_key
   ```

3. Place the competition data in `data-2/`:
   ```
   data-2/
   ├── knowledge_base/   # product markdown files
   ├── questions.csv
   └── sample_submission.csv
   ```

## Usage

Open `starter_kit_FahMai_RAG.ipynb` and run all cells top to bottom.

- Set `N_QUESTIONS = 100` at the top for a full run (default)
- Set `N_QUESTIONS = 10` for a quick demo
- The pipeline **resumes automatically** if `submission.csv` already exists — it skips already-answered questions

Output: `submission.csv` with columns `id, answer`

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `N_QUESTIONS` | `100` | Number of questions to answer |
| `TOP_K` | `5` | Number of chunks passed to LLM |
| `DATA_DIR` | `data-2` | Path to competition data |

## Dependencies

- `pythainlp` — Thai tokenization for BM25
- `rank-bm25` — BM25 index
- `numpy` — embedding similarity
- `requests` — ThaiLLM / BGE-M3 API calls
- `python-dotenv` — API key management
