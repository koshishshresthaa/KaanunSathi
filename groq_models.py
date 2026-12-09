"""
Groq models plugged into the official RAPTOR library (raptor/), through its own extension points:
BaseSummarizationModel and BaseQAModel. This is the "custom models" pattern from the RAPTOR README;
the raptor/ package itself is used unmodified.
"""

import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

from raptor import BaseQAModel, BaseSummarizationModel

load_dotenv()

# Model RAPTOR uses to write summaries while building trees. Defaults to the app's model; can be
# set separately (Groq's free daily token limit is per model).
GROQ_MODEL = os.getenv("RAPTOR_GROQ_MODEL") or os.getenv(
    "GROQ_MODEL", "openai/gpt-oss-20b"
)

# Summaries are cached on disk, so a tree build that stops (e.g. on Groq's daily limit) resumes
# without paying for the summaries it already made.
CACHE_DIR = Path(__file__).resolve().parent / ".raptor_cache"

# gpt-oss is a reasoning model: its hidden reasoning tokens count against max_tokens, so we add
# headroom on top of the summary length RAPTOR asks for.
REASONING_HEADROOM = 1024

# The Groq client waits for the `retry-after` the API sends on a 429 (rate limit) and retries,
# which is what keeps tree building inside the free tier's tokens-per-minute limit.
_client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=12)


def _chat(messages, max_tokens):
    response = _client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0,
        max_tokens=max_tokens + REASONING_HEADROOM,
        reasoning_effort="low",
    )
    return (response.choices[0].message.content or "").strip()


class GroqSummarizationModel(BaseSummarizationModel):
    """RAPTOR's GPT3TurboSummarizationModel prompt (plus a word limit, see below), served by Groq."""

    def summarize(self, context, max_tokens=150):
        key = hashlib.sha256(
            json.dumps([GROQ_MODEL, max_tokens, context]).encode()
        ).hexdigest()
        cached = CACHE_DIR / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text())["summary"]

        summary = _chat(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    # RAPTOR's prompt, plus a length limit: RAPTOR relies on max_tokens to cut summaries
                    # at ~100 tokens, but gpt-oss needs extra max_tokens for its hidden reasoning,
                    # so the length has to be stated in the prompt instead.
                    "content": f"Write a summary of the following, including as many key details as possible, in at most {max_tokens} words: {context}:",
                },
            ],
            max_tokens,
        )
        # RAPTOR's OpenAI models return the exception object as the "summary" on failure, which
        # would silently put an error message into the tree. Fail loudly instead.
        if not summary:
            raise RuntimeError("Groq returned an empty summary")
        CACHE_DIR.mkdir(exist_ok=True)
        cached.write_text(json.dumps({"summary": summary}))
        return summary


class GroqQAModel(BaseQAModel):
    """Same prompt as RAPTOR's GPT3TurboQAModel. Only used by RetrievalAugmentation.answer_question();
    the chatbot itself answers with generator.py."""

    def answer_question(self, context, question, max_tokens=150):
        return _chat(
            [
                {"role": "system", "content": "You are Question Answering Portal"},
                {
                    "role": "user",
                    "content": f"Given Context: {context} Give the best full answer amongst the option to question {question}",
                },
            ],
            max_tokens,
        )
