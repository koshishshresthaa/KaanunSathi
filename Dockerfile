# Container image for the backend, for any Docker host (e.g. Google Cloud Run).
# The live deployment uses Modal instead: see modal_app.py.
FROM python:3.12-slim

# Run as a non-root user.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    TIKTOKEN_CACHE_DIR=/home/user/.cache/tiktoken \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the embedding models and tokenizer now, so a cold start doesn't.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/multi-qa-mpnet-base-cos-v1'); S('sentence-transformers/all-MiniLM-L6-v2'); import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY --chown=user . .

# Build the router's summary store (embeddings only, no LLM; the key is just a placeholder).
RUN GROQ_API_KEY=build-placeholder python build_trees.py --summaries-only

EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
