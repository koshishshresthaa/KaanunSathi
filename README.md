# KaanunSathi: a Nepali law chatbot (RAPTOR + RAG)

KaanunSathi ("law companion") answers questions about Nepali law from the text of the acts themselves.
It currently covers:

- **Labour Act, 2017 (2074)**
- **Passport Act, 2019 (2076)**
- **Election Commission Act, 2017 (2073)**

> Built for learning and demonstration. Answers can be wrong; check the official act before relying on them.

## How it works

```
                ┌───────────────────────── indexing (once, build_trees.py) ─────────────────────────┐
  act PDF ──► text ──► RAPTOR: 100-token chunks ─► embed (SBert) ─► cluster (UMAP + GMM) ─► summarise
                       (Groq) ─► repeat on the summaries ─► trees/<Act>.pkl (leaves + all summary layers)
                └────────────────────────────────────────────────────────────────────────────────────┘

  Next.js UI ──► POST /api/chat ──► FastAPI (api.py)
                                     1. Router (collectionrouter.py): closest act summary + LLM picks the act
                                        (or "Invalid" for out-of-scope questions)
                                     2. Retrieve from that act's RAPTOR tree (collapsed-tree search over
                                        chunks and summaries at every level)
                                     3. Generator (generator.py): rewrites the question using chat history,
                                        answers only from the retrieved context
                         ◄── streamed answer + the act used + the retrieved sources
```

- **RAPTOR**: the official implementation ([parthsarthi03/raptor](https://github.com/parthsarthi03/raptor),
  MIT), included in `raptor/` unmodified. Groq is plugged in through RAPTOR's own
  `BaseSummarizationModel` / `BaseQAModel` classes (`groq_models.py`).
- **LLM**: `openai/gpt-oss-20b` on [Groq](https://groq.com) (free tier).
- **Embeddings**: `multi-qa-mpnet-base-cos-v1` (RAPTOR trees), `all-MiniLM-L6-v2` (router).
- **Backend**: FastAPI + LangChain, hosted on Modal (serverless, scales to zero).
- **Frontend**: Next.js + Tailwind CSS, hosted on Vercel (free).

## Project layout

| Path | What it is |
|---|---|
| `api.py` | FastAPI app used by the frontend |
| `main.py` | Original Streamlit app (still works) |
| `collectionrouter.py` | Picks which act a question is about |
| `generator.py` | History-aware retrieval chain that writes the answer |
| `raptor/` | Official RAPTOR library (unmodified) |
| `groq_models.py` | Groq summarisation/QA models for RAPTOR |
| `raptor_retriever.py` | Makes a RAPTOR tree usable as a LangChain retriever |
| `build_trees.py` | Builds `trees/*.pkl` and the router's `summaryvectorstore/` |
| `documenthandler.py` | Loads the PDFs |
| `frontend/` | Next.js app |
| `modal_app.py` | Deploys the backend to Modal |

## Run locally

Needs Python 3.12, Node 20+, and a free [Groq API key](https://console.groq.com/keys).

```bash
# backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_..." > .env
python build_trees.py            # only if trees/ is empty: builds the RAPTOR trees (~15 min on the free tier)
python build_trees.py --summaries-only   # builds the router's summary store (seconds)
uvicorn api:app --reload --port 8000

# frontend (second terminal)
cd frontend
cp .env.example .env.local       # NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev                      # http://localhost:3000
```

The original Streamlit UI still runs with `streamlit run main.py`.

## Deploy (free)

**Backend → [Modal](https://modal.com)** (serverless; scales to zero, free monthly credits)

```bash
pip install modal && modal setup                     # one-time login
modal secret create kaanunsathi GROQ_API_KEY=gsk_... \
    ALLOWED_ORIGINS=https://kaanunsathi.vercel.app \
    'ALLOWED_ORIGIN_REGEX=^https://kaanunsathi(-[a-z0-9-]+)?\.vercel\.app$'
modal deploy modal_app.py                            # prints the public API URL
```

`modal_app.py` builds an image with the requirements, the embedding models, the code and the
`trees/`, and serves the unchanged `api.py`. Check `<url>/api/health`.

To redeploy automatically on every push to `master`, create a Modal token
(modal.com → Settings → API tokens) and add it to the GitHub repo as the secrets
`MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`; `.github/workflows/deploy-backend.yml` does the rest.

**Frontend → Vercel**

1. Import the GitHub repo in [Vercel](https://vercel.com/new) and set **Root Directory** to `frontend`.
2. Add the environment variable `NEXT_PUBLIC_API_URL` = the Modal URL from above.
3. Deploy. Every push to `master` redeploys.

Free-tier notes: the backend sleeps after 2 minutes without traffic and only wakes when someone asks a question,
which takes about a minute
(the UI says so while it waits). Groq's free tier allows about 8,000 tokens per minute and 200,000
per day, so the API limits each visitor to a few questions per minute.

The `Dockerfile` builds the same backend for any other container host (e.g. Google Cloud Run).

## Adding an act

1. Put the PDF in `pdfs/` and add it to `ACT_PDFS` in `build_trees.py`.
2. Add a summary and the collection name in `collectionrouter.py`, and the act in `frontend/src/lib/acts.ts`.
3. Run `python build_trees.py <CollectionName>`.
