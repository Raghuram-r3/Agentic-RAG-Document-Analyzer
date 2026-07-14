"""
evaluation/evaluate.py
-----------------------
RAGAS evaluation pipeline for the Agentic RAG Document Analyzer.

Loads a question/answer evaluation dataset from data/eval_dataset.json,
runs RAGAS metrics, and saves results to data/eval_results.json.

Usage:
    python evaluation/evaluate.py [--dataset PATH] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


def load_eval_dataset(path: str) -> list[dict]:
    """Load evaluation Q&A pairs from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(dataset_path: str, output_path: str) -> dict:
    """Run RAGAS evaluation and return results dict.

    Args:
        dataset_path: Path to eval_dataset.json
        output_path:  Path to save eval_results.json

    Returns:
        Dict with RAGAS metric scores and metadata.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    raw = load_eval_dataset(dataset_path)

    # RAGAS expects specific keys
    data = {
        "question":   [row["question"] for row in raw],
        "answer":     [row["answer"] for row in raw],
        "contexts":   [row["contexts"] for row in raw],
        "ground_truth": [row["ground_truth"] for row in raw],
    }
    hf_dataset = Dataset.from_dict(data)

    print(f"Running RAGAS evaluation on {len(raw)} samples…")
    
    from agents.llm_factory import get_llm
    from ingestion.embedder import _get_model
    from langchain_core.embeddings import Embeddings
    
    class CustomEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return _get_model().encode(texts).tolist()
        def embed_query(self, text):
            return _get_model().encode(text).tolist()
            
    judge_llm = get_llm(temperature=0.0)
    judge_embeddings = CustomEmbeddings()
    
    try:
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        ragas_llm = LangchainLLMWrapper(judge_llm)
        ragas_emb = LangchainEmbeddingsWrapper(judge_embeddings)
    except ImportError:
        ragas_llm = judge_llm
        ragas_emb = judge_embeddings

    scores = evaluate(
        hf_dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=ragas_llm,
        embeddings=ragas_emb,
    )

    result = {
        "evaluated_at": datetime.utcnow().isoformat() + "Z",
        "num_samples": len(raw),
        "faithfulness":        round(float(scores["faithfulness"]), 4),
        "answer_relevancy":    round(float(scores["answer_relevancy"]), 4),
        "context_recall":      round(float(scores["context_recall"]), 4),
        "context_precision":   round(float(scores["context_precision"]), 4),
        "targets": {
            "faithfulness":     0.92,
            "answer_relevancy": 0.92,
        },
    }

    # Save results
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def print_summary(result: dict) -> None:
    """Print a formatted summary table to stdout."""
    print("\n" + "=" * 52)
    print("  RAGAS Evaluation Results")
    print("=" * 52)
    print(f"  Samples evaluated  : {result['num_samples']}")
    print(f"  Evaluated at       : {result['evaluated_at']}")
    print("-" * 52)
    metrics = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
    for m in metrics:
        score = result[m]
        target = result.get("targets", {}).get(m)
        status = ""
        if target is not None:
            status = "✅" if score >= target else "❌"
        print(f"  {m:<22} : {score:.4f}  {status}")
    print("=" * 52 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument(
        "--dataset",
        default="data/eval_dataset.json",
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--output",
        default="data/eval_results.json",
        help="Path to save evaluation results JSON",
    )
    args = parser.parse_args()

    results = run_evaluation(args.dataset, args.output)
    print_summary(results)
    print(f"Results saved to: {args.output}")
