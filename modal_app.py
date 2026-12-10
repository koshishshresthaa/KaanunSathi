"""
Runs the KaanunSathi backend (api.py, unchanged) on Modal: https://modal.com

    modal deploy modal_app.py        # build + deploy; prints the public URL
    modal serve modal_app.py         # temporary dev deployment that reloads on file changes

Needs a Modal secret named "kaanunsathi" holding GROQ_API_KEY (and optionally
ALLOWED_ORIGINS / ALLOWED_ORIGIN_REGEX for the frontend's URLs).
"""

import modal

APP_DIR = "/root/app"
EMBEDDING_MODELS = [
    "sentence-transformers/multi-qa-mpnet-base-cos-v1",  # RAPTOR trees (raptor.SBertEmbeddingModel)
    "sentence-transformers/all-MiniLM-L6-v2",  # router summary store (models.py)
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "TIKTOKEN_CACHE_DIR": "/root/.cache/tiktoken",
        }
    )
    # Bake the embedding models and tokenizer into the image, so a cold start doesn't download them.
    .run_commands(
        'python -c "from sentence_transformers import SentenceTransformer as S; '
        + "; ".join(f"S('{m}')" for m in EMBEDDING_MODELS)
        + "; import tiktoken; tiktoken.get_encoding('cl100k_base')\""
    )
    .add_local_dir(
        ".",
        remote_path=APP_DIR,
        copy=True,
        ignore=[
            ".git",
            ".venv",
            "**/__pycache__",
            "frontend",
            "pdfs",
            "deploy",
            ".github",
            ".raptor_cache", ".ruff_cache",
            ".env",
            "lawfinalvectorstore",
            "summaryvectorstore",
            "*.md",
        ],
    )
    .workdir(APP_DIR)
    # Router's summary store: embeddings only, no LLM call. models.py builds a Groq client at
    # import time, so it needs some value for the key here; the real key comes from the secret.
    .run_commands("GROQ_API_KEY=unused python build_trees.py --summaries-only")
)

app = modal.App("kaanunsathi-api", image=image)


@app.function(
    secrets=[modal.Secret.from_name("kaanunsathi")],
    cpu=1.0,
    memory=2048,  # torch + two embedding models + the RAPTOR trees fit in ~1.5 GB
    scaledown_window=120,  # stay warm 2 min after the last request, then scale to zero
    max_containers=1,  # cost ceiling: one container (serves up to 20 requests at once)
    timeout=300,
)
@modal.concurrent(max_inputs=20)  # one container serves many visitors at once
@modal.asgi_app()
def web():
    import os
    import sys

    os.chdir(APP_DIR)  # the backend uses paths relative to the project folder
    sys.path.insert(0, APP_DIR)
    from api import app as fastapi_app

    return fastapi_app
