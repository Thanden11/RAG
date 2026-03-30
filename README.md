# FahMai RAG — Hybrid Retrieval Pipeline

A Retrieval-Augmented Generation (RAG) system for the FahMai electronics store Q&A competition. Answers multiple-choice questions about products using a hybrid search pipeline over a Thai-language knowledge base.

## Pipeline Overview

```
Question → Query Rewrite → Dense + BM25 Retrieval → RRF Fusion → LLM → Answer
```

1. **Query Rewrite** — strips noise from the raw question; preserves brand/model names
2. **Dense Retrieval** — BGE-M3 embeddings via ThaiLLM API (uses rewritten query)
3. **BM25 Retrieval** — keyword-based search with PyThaiNLP tokenization (uses original question)
4. **Hybrid RRF** — Reciprocal Rank Fusion combines both retrieval results
5. **LLM Answer** — Pathumma model via ThaiLLM API, answers from retrieved context only

---

## Chunking Strategy

Documents are Markdown files from the FahMai knowledge base. Each file is split into chunks using a **header-based sliding window**, then enriched with the document title.

### How it works

1. **Split on Markdown headers** — the text is broken at every `# Heading` line using a regex split:
   ```
   re.split(r'(^#+ .*$)', text, flags=re.MULTILINE)
   ```
2. **One header per chunk** — each chunk holds exactly one header and its following body text. When a new header is encountered, the current chunk is flushed and a new one starts.
3. **Character limit (1000 chars)** — if adding the next section would exceed 1000 characters, the current chunk is flushed first. Sections that are themselves longer than 1000 chars are hard-split at that boundary.
4. **Title prefix** — every chunk is prefixed with `Document title: <title>` extracted from the top-level `#` heading of the source file. This ensures the model always knows which product or policy a chunk belongs to, even without surrounding context.

**Example output chunk:**
```
Document title: Watch S3 Ultra
## กันน้ำ
กันน้ำได้สูงสุด 5 ATM เหมาะสำหรับว่ายน้ำและดำน้ำตื้น...
```

All chunks are saved to disk (`chunks.pkl`, `chunk_embeddings.npy`) so re-embedding is not needed after a kernel restart.

---

## Query Rewriting Strategy

Raw Thai questions contain filler words, pronouns, and polite particles that hurt retrieval quality. The query rewriter strips this noise while keeping the semantically important parts.

### What gets removed
| Category | Examples |
|----------|---------|
| Action verbs unrelated to search | ซื้อ, มา, เอา |
| Pronouns | ผม, ฉัน, เรา |
| Polite particles | ครับ, ค่ะ, นะ |
| Redundant nouns | นาฬิกา (when Watch is already in the name) |

### What is preserved
- Brand and model names — exactly as written in the original question, no additions
- Core question terms — ได้ไหม, อย่างไร, เท่าไหร่, กี่, etc.

### Example
```
Original : ซื้อแท่นชาร์จ QiPad 15 มาชาร์จนาฬิกา Watch S3 Ultra ได้ไหมครับ
Rewritten: แท่น ชาร์จ QiPad 15 ชาร์จ Watch S3 Ultra ได้ไหม
```

### How it is applied

The rewritten query and the original question are used **asymmetrically**:

- **Dense retrieval (BGE-M3)** uses the **rewritten** query — cleaner text produces better embeddings
- **BM25** uses the **original** question — keyword overlap benefits from the full, unmodified text

This split is implemented in `hyde_retrieve_chunks`:
```python
def hyde_retrieve_chunks(query):
    rewritten = rewrite_query(query)
    d_idx, _ = dense_retrieve(rewritten, chunk_embeddings, k=TOP_K * 2)
    b_idx, _ = bm25_retrieve(query, k=TOP_K * 2)
    # RRF fusion ...
```

The final top-K chunks from both lists are merged with **Reciprocal Rank Fusion (RRF)**:

$$\text{score}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)}$$

where $k = 60$.

---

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
| `CHUNK_MAX_CHARS` | `1000` | Max characters per chunk |
| `DATA_DIR` | `data-2` | Path to competition data |

## Dependencies

- `pythainlp` — Thai tokenization for BM25
- `rank-bm25` — BM25 index
- `numpy` — embedding similarity
- `requests` — ThaiLLM / BGE-M3 API calls
- `python-dotenv` — API key management
