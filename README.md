# 8-Week RAG Challenge

Every layer of a retrieval-augmented generation (RAG) system, built from scratch in Python, one layer a week. Everything runs locally on [Ollama](https://ollama.com/): no cloud APIs, no framework doing the retrieval for you.

Built by [Surender Kumar](https://www.linkedin.com/in/surender-kumar-data) as a build-in-public series. Each week has a LinkedIn write-up explaining the decisions behind the code.

**Live demo of week 8:** [surender-crag.streamlit.app](https://surender-crag.streamlit.app/). Load the sample policy and try the three example questions to see each route.

## How week 8 decides where an answer comes from

```mermaid
flowchart TD
    Q[Question] --> R[Retrieve top passages from the vector index]
    R --> G{LLM grader: do the passages answer it?}
    G -->|CORRECT| D[Answer from documents only]
    G -->|AMBIGUOUS| W1[Rewrite question as a search query]
    G -->|INCORRECT| W2[Rewrite question as a search query]
    W1 --> S1[DuckDuckGo search]
    W2 --> S2[DuckDuckGo search]
    S1 --> F[Answer from documents and web]
    S2 --> E[Answer from web only]
    G -.->|not CORRECT, comparison on| P[Plain RAG answer from the same passages, shown side by side]
```

## What each week adds

| Week | Layer | What it does | Key libraries | Run it |
| --- | --- | --- | --- | --- |
| 1 | Naive RAG | Chunking with overlap, Nomic embeddings, cosine-similarity search, answers grounded in retrieved chunks with sources | NumPy, Streamlit | `streamlit run week1.py` |
| 2 | Hybrid search | BM25 keyword search alongside dense vectors, merged with Reciprocal Rank Fusion (k = 60) | rank_bm25 | `streamlit run week2.py` |
| 3 | Reranking | Metadata pre-filtering, wide first-pass retrieval, then a cross-encoder rerank (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | sentence-transformers | `streamlit run week3.py` |
| 4 | Evaluation | Golden Q&A set, LLM-as-judge scoring for retrieval hit rate, faithfulness and answer relevance, with judge calibration | Ollama only | `python week4_v2.py` |
| 5 | Query transformation | Multi-query expansion and HyDE, with a mode that runs standard, multi-query and HyDE retrieval side by side | Streamlit | `streamlit run week5.py` |
| 6 | Agentic RAG | ReAct loop where the model chooses between a local vector store and live web search, with a step limit | ddgs | `streamlit run week6.py` |
| 7 | Production API | FastAPI backend with server-sent-event streaming, time-to-first-token reporting and a semantic cache | FastAPI, Uvicorn | `python week7.py` |
| 8 | Corrective RAG | An LLM grader marks retrieved context CORRECT, AMBIGUOUS or INCORRECT, then answers from documents, rewrites the query and adds web results, or falls back to the web. Shadow mode shows the uncorrected answer beside the corrected one | ddgs, Streamlit | `streamlit run week8.py` |

## Getting started

You need Python 3.10+ and Ollama. Pull the two default models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Clone the repo:

```bash
git clone https://github.com/surender98/8-Weeks-RAG.git
cd 8-Weeks-RAG
```

Each week is a single file in its own folder. Install that week's packages, then run it:

```bash
cd week-01-rag-fundamentals
pip install -r requirements.txt
streamlit run week1.py
```

Sample documents are included: `week-01-rag-fundamentals/iso27001.pdf` and the policy, handbook and report PDFs in `week-03-reranking-metadata/sample_docs/`.

## Run week 8 without Ollama

Week 8 can also use a hosted, OpenAI-compatible model (Groq, OpenRouter and others) with CPU embeddings from fastembed, so it runs on a free server with no GPU. Set these environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_BACKEND` | `ollama` | Set to `openai` to use a hosted model |
| `LLM_API_KEY` | none | API key for the hosted model |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Model name at that endpoint |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed embedding model |
| `MAX_QUERIES_PER_SESSION` | `20` | Question limit per browser session in hosted mode |

With Docker:

```bash
cd week-08-advanced-architectures
docker build -t crag-studio .
docker run -p 8501:8501 -e LLM_API_KEY=your_key crag-studio
```

**Free hosting on Streamlit Community Cloud.** Create an app from this repo with main file `week-08-advanced-architectures/week8.py` and Python 3.11. Under Advanced settings, add these secrets:

```toml
LLM_BACKEND = "openai"
LLM_API_KEY = "your_key"
```

`deploy/huggingface-space/` holds a Dockerfile and Space card for Hugging Face Spaces, which now need a paid plan for Docker apps.

## Week-specific notes

**Week 4 (evaluation).** `week4_v2.py` picks a generator and a separate judge model from whatever you have installed in Ollama. Options:

```bash
python week4_v2.py --generator llama3.2 --judge mistral
python week4_v2.py --skip-calibration    # skip the judge calibration step
python week4_v2.py --calibrate-only      # only check the judge against known answers
```

Pass thresholds are 0.90 hit rate, 0.95 faithfulness, 0.90 relevance and 0.85 judge agreement. Results are written to `eval_results/`.

**Week 7 (production API).** `python week7.py` starts the server at http://127.0.0.1:8000, which serves a small web UI. Main endpoints:

| Endpoint | Purpose |
| --- | --- |
| `POST /upload` | Add a PDF to the index |
| `GET /chat/stream` | Stream an answer token by token (server-sent events) |
| `GET /cache/stats`, `GET /cache/nearest` | See cache hits and the closest cached question |
| `POST /cache/threshold` | Change the cache similarity threshold while it runs |
| `GET /health` | Health check |

The cache holds up to 500 entries for one hour each, evicts the least recently used, and treats a question as a repeat at cosine similarity 0.85.

## What I learned

- **Test thresholds against real data.** My first semantic cache used a 0.95 similarity threshold. With `nomic-embed-text`, real paraphrases scored 0.78 to 0.91, so the cache silently missed them. Measuring real query pairs moved it to 0.85.
- **Deduplicate by best score.** In multi-query retrieval, keeping the first copy of a chunk dropped chunks that scored higher on a rephrased query.
- **Rewrite on INCORRECT too.** Standard CRAG diagrams only rewrite the query on AMBIGUOUS. If the internal context is wrong, the original query usually makes a poor web search as well.
- **Ask a small judge for a reason.** A plain GRADE line plus a REASON line was more reliable from small local models than JSON, and easier to debug.

## Next steps

- Package week 7 with Docker
- Publish a results table from the week 4 evaluation suite
