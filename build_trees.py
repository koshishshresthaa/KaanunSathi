"""
Builds everything the chatbot retrieves from:

  1. trees/<Collection>.pkl - one RAPTOR tree per act, built with the official RAPTOR library
                              (raptor/), Groq for summaries and SBert for embeddings.
  2. summaryvectorstore/    - the router's store of act summaries (the line that used to be
                              commented out in collectionrouter.py). Needs no LLM.

Usage:
    python build_trees.py                     # build all trees + the summary store
    python build_trees.py PassportAct         # build one tree (+ the summary store)
    python build_trees.py --summaries-only    # only the summary store (used by the Dockerfile)
"""

import argparse
import os
import shutil
import time

from documenthandler import DocumentHandler

ACT_PDFS = {
    "TheLaborAct": "pdfs/labour_act.pdf",
    "PassportAct": "pdfs/passport_act.pdf",
    "ElectionCommissionAct": "pdfs/election_commission_act.pdf",
}
TREES_DIR = "trees"
SUMMARY_STORE_DIR = "./summaryvectorstore"


def raptor_config():
    from groq_models import GroqQAModel, GroqSummarizationModel
    from raptor import RetrievalAugmentationConfig, SBertEmbeddingModel

    return RetrievalAugmentationConfig(
        summarization_model=GroqSummarizationModel(),
        qa_model=GroqQAModel(),
        embedding_model=SBertEmbeddingModel(),  # RAPTOR's default SBert model
    )


def build_tree(collection: str, config) -> None:
    from raptor import RetrievalAugmentation

    started = time.monotonic()
    text = DocumentHandler(ACT_PDFS[collection]).load_documents()
    print(f"\n=== {collection}: {len(text):,} characters")

    ra = RetrievalAugmentation(config=config)
    ra.add_documents(text)

    os.makedirs(TREES_DIR, exist_ok=True)
    ra.save(f"{TREES_DIR}/{collection}.pkl")
    tree = ra.tree
    print(
        f"=== {collection}: {len(tree.leaf_nodes)} leaf nodes, {len(tree.all_nodes)} nodes in total, "
        f"{tree.num_layers} summary layers, {time.monotonic() - started:.0f}s"
    )


def build_summary_store() -> None:
    from langchain_chroma import Chroma

    from collectionrouter import top_level_summaries_templates
    from models import embedding_model

    shutil.rmtree(SUMMARY_STORE_DIR, ignore_errors=True)
    Chroma.from_texts(
        texts=top_level_summaries_templates,
        embedding=embedding_model,
        persist_directory=SUMMARY_STORE_DIR,
    )
    print(
        f"=== summary store: {len(top_level_summaries_templates)} summaries -> {SUMMARY_STORE_DIR}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "acts", nargs="*", help=f"acts to build (default: all): {', '.join(ACT_PDFS)}"
    )
    parser.add_argument(
        "--summaries-only",
        action="store_true",
        help="only build the router's summary store",
    )
    args = parser.parse_args()
    unknown = [a for a in args.acts if a not in ACT_PDFS]
    if unknown:
        parser.error(f"unknown act(s): {', '.join(unknown)}")

    build_summary_store()
    if args.summaries_only:
        return

    config = raptor_config()
    for collection in args.acts or ACT_PDFS:
        build_tree(collection, config)


if __name__ == "__main__":
    main()
