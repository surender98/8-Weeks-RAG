# Runs the Corrective RAG Studio with a hosted, OpenAI-compatible LLM.
# Build:  docker build -t crag-studio .
# Run:    docker run -p 8501:8501 -e LLM_API_KEY=your_key crag-studio
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time so the first question is fast.
ENV FASTEMBED_CACHE_PATH=/app/.fastembed
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY week8.py .
RUN chown -R user:user /app
USER user

ENV LLM_BACKEND=openai \
    LLM_BASE_URL=https://api.groq.com/openai/v1 \
    LLM_MODEL=llama-3.1-8b-instant \
    MAX_QUERIES_PER_SESSION=20

EXPOSE 8501
CMD ["streamlit", "run", "week8.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
