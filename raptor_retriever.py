"""
Lets generator.py (LangChain) retrieve from a RAPTOR tree. This takes the place of the per-act
Chroma collection in lawfinalvectorstore: same interface (a LangChain retriever), but the
documents come from the official RAPTOR TreeRetriever's collapsed-tree search over every layer
(leaf chunks and summaries together).
"""

import os
from functools import lru_cache

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

TREES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trees")

# RAPTOR's own defaults for RetrievalAugmentation.retrieve() are top_k=10, max_tokens=3500.
# Leaves and summaries are ~100 tokens each, so 10 nodes stay well under max_tokens.
TOP_K = 10
MAX_TOKENS = 3500


@lru_cache
def load_raptor(collection: str):
    """Load an act's tree once and keep it in memory. Returns None if there is no tree for it
    (e.g. the router answered "Greetings"), which behaves like the old empty Chroma collection."""
    from groq_models import GroqQAModel, GroqSummarizationModel
    from raptor import (
        RetrievalAugmentation,
        RetrievalAugmentationConfig,
    )

    path = os.path.join(TREES_DIR, f"{collection}.pkl")
    if not os.path.exists(path):
        return None
    config = RetrievalAugmentationConfig(
        summarization_model=GroqSummarizationModel(),
        qa_model=GroqQAModel(),
        embedding_model=_embedding_model(),
    )
    return RetrievalAugmentation(config=config, tree=path)


@lru_cache
def _embedding_model():
    from raptor import SBertEmbeddingModel

    return SBertEmbeddingModel()  # must match the model the trees were built with


class RaptorRetriever(BaseRetriever):
    collection: str
    top_k: int = TOP_K
    max_tokens: int = MAX_TOKENS

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        ra = load_raptor(self.collection)
        if ra is None:
            return []
        retriever = ra.retriever  # raptor.TreeRetriever
        nodes, _context = retriever.retrieve_information_collapse_tree(
            query, self.top_k, self.max_tokens
        )
        return [
            Document(
                page_content=node.text,
                metadata={
                    "collection": self.collection,
                    "node_index": node.index,
                    # 0 = leaf chunk of the act's text, 1+ = RAPTOR summary layer
                    "layer": retriever.tree_node_index_to_layer[node.index],
                },
            )
            for node in nodes
        ]


def get_raptor_retriever(collection: str) -> RaptorRetriever:
    return RaptorRetriever(collection=collection)
