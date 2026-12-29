# Hugging Face Space for the week 8 Corrective RAG Studio.
# It builds straight from the GitHub repo, so this Dockerfile and README.md
# are the only files the Space needs. Use "Factory rebuild" to pull new code.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/surender98/8-Weeks-RAG.git /src

RUN useradd -m -u 1000 user
WORKDIR /src/week-08-advanced-architectures
RUN pip install --no-cache-dir -r requirements.txt

ENV FASTEMBED_CACHE_PATH=/src/.fastembed
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
RUN chown -R user:user /src
USER user

ENV LLM_BACKEND=openai \
    LLM_BASE_URL=https://api.groq.com/openai/v1 \
    LLM_MODEL=llama-3.1-8b-instant \
    MAX_QUERIES_PER_SESSION=20

EXPOSE 8501
CMD ["streamlit", "run", "week8.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
