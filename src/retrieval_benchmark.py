import argparse
import json
from pathlib import Path

from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import Retriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET = (
    PROJECT_ROOT / "data" / "benchmark_dataset.json"
)


def calculate_query_metrics(
    retrieved_results,
    relevant_chunk_ids,
    k
):
    relevant_ids = set(relevant_chunk_ids)

    retrieved_ids = [
        result["id"]
        for result in retrieved_results[:k]
    ]

    retrieved_relevant = [
        chunk_id
        for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    ]

    relevant_count = len(retrieved_relevant)

    # Precision@K uses K as the denominator.
    precision = relevant_count / k if k > 0 else 0.0

    recall = (
        relevant_count / len(relevant_ids)
        if relevant_ids else 0.0
    )

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    hit_rate = 1.0 if relevant_count > 0 else 0.0

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit_rate_at_k": hit_rate,
        "retrieved_ids": retrieved_ids,
        "relevant_ids": list(relevant_ids)
    }


def run_benchmark(
    retriever,
    dataset_path=DEFAULT_DATASET,
    top_k=None
):
    with open(
        dataset_path,
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    k = (
    top_k
    if top_k is not None
    else dataset.get("top_k", 5)
)
    queries = dataset["queries"]

    if k <= 0:
        raise ValueError("top_k must be greater than zero")

    if not queries:
        raise ValueError("Benchmark dataset has no queries")

    query_results = []

    for item in queries:

        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        retrieved = retriever.retrieve(
            question,
            top_k=k
        )

        
def run_benchmark(
    retriever,
    dataset_path=DEFAULT_DATASET,
    top_k=None,
    document_id=None
):
    with open(
        dataset_path,
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    k = (
        top_k
        if top_k is not None
        else dataset.get("top_k", 5)
    )

    queries = dataset["queries"]

    if k <= 0:
        raise ValueError("top_k must be greater than zero")

    if not queries:
        raise ValueError("Benchmark dataset has no queries")

    query_results = []

    for item in queries:

        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        retrieved = retriever.retrieve(
            question,
            top_k=k,
            document_id=document_id
        )

        metrics = calculate_query_metrics(
            retrieved,
            relevant_ids,
            k
        )

        query_results.append({
            "question": question,
            **metrics
        })

    total = len(query_results)

    summary = {
        "total_queries": total,
        "top_k": k,
        "precision_at_k": sum(
            item["precision_at_k"]
            for item in query_results
        ) / total,
        "recall_at_k": sum(
            item["recall_at_k"]
            for item in query_results
        ) / total,
        "mrr": sum(
            item["reciprocal_rank"]
            for item in query_results
        ) / total,
        "hit_rate_at_k": sum(
            item["hit_rate_at_k"]
            for item in query_results
        ) / total
    }

    return summary, query_results


def main():

    parser = argparse.ArgumentParser(
        description="DocuMind AI Retrieval Benchmark"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET),
        help="Path to benchmark JSON dataset"
    )

    args = parser.parse_args()

    print("\nInitializing DocuMind AI components...")

    generator = EmbeddingGenerator()
    store = VectorStore()

    retriever = Retriever(
        embedding_generator=generator,
        vector_store=store
    )

    summary, results = run_benchmark(
        retriever,
        dataset_path=args.dataset,
        top_k=args.top_k
    )

    print("\n" + "=" * 65)
    print("DOCUMIND AI — RETRIEVAL BENCHMARK")
    print("=" * 65)

    for index, result in enumerate(results, start=1):

        print(f"\nQuery {index}: {result['question']}")

        print(
            "Precision@K:",
            f"{result['precision_at_k']:.4f}"
        )

        print(
            "Recall@K:",
            f"{result['recall_at_k']:.4f}"
        )

        print(
            "Reciprocal Rank:",
            f"{result['reciprocal_rank']:.4f}"
        )

        print(
            "Hit@K:",
            f"{result['hit_rate_at_k']:.0f}"
        )

        print("Retrieved IDs:")

        for chunk_id in result["retrieved_ids"]:
            print("  -", chunk_id)

    print("\n" + "=" * 65)
    print("OVERALL BENCHMARK RESULTS")
    print("=" * 65)

    print("Total Queries:", summary["total_queries"])
    print("Top K:", summary["top_k"])

    print(
        "Precision@K:",
        f"{summary['precision_at_k']:.4f}"
    )

    print(
        "Recall@K:",
        f"{summary['recall_at_k']:.4f}"
    )

    print(
        "MRR:",
        f"{summary['mrr']:.4f}"
    )

    print(
        "Hit Rate@K:",
        f"{summary['hit_rate_at_k']:.4f}"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()