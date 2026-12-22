########################################################################################
## With relevant chunk IDs not available for the qa eval datset, we did not run this code.
########################################################################################
import json
from pathlib import Path
from statistics import mean

#from src.config import PROJECT_ROOT
from src.ingestion.ids import generate_chunk_id
from src.retrieval.basic_retriever import get_vector_store
from src.retrieval.advanced_retriever import get_advanced_retriever

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


TOP_K = 5
CANDIDATE_K = 10

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "qa_dataset.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "evaluation_results.json"
)


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_retrievers():
    """
    Initialize both retrieval approaches once.
    """

    vector_store = get_vector_store()

    basic_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )

    advanced_retriever = get_advanced_retriever(
        candidate_k=CANDIDATE_K,
        final_k=TOP_K
    )

    return basic_retriever, advanced_retriever


def get_stored_chunk_ids():
    """
    Retrieve the IDs currently stored in ChromaDB.
    """

    vector_store = get_vector_store()

    records = vector_store.get(
        include=["metadatas"]
    )

    return set(records["ids"])


def documents_to_chunk_ids(documents, stored_ids):
    """
    Reconstruct deterministic ChromaDB IDs from Documents.
    """

    chunk_ids = []

    for document in documents:
        chunk_id = generate_chunk_id(document)

        if chunk_id not in stored_ids:
            raise ValueError(
                f"Could not match retrieved document to ChromaDB ID: "
                f"{chunk_id}. Check your ID generation logic."
            )

        chunk_ids.append(chunk_id)

    # Remove repeated results while preserving retrieval order.
    return list(dict.fromkeys(chunk_ids))


def evaluate_question(
    question_data,
    basic_retriever,
    advanced_retriever,
    stored_ids
):
    question = question_data["question"]
    relevant_ids = question_data["relevant_chunk_ids"]

    # Run basic vector retrieval.
    basic_docs = basic_retriever.invoke(question)

    # Run advanced retrieval.
    advanced_docs = advanced_retriever(question)

    # Convert Documents into actual ChromaDB IDs.
    basic_ids = documents_to_chunk_ids(
        basic_docs,
        stored_ids
    )

    advanced_ids = documents_to_chunk_ids(
        advanced_docs,
        stored_ids
    )

    return {
        "question_id": question_data["id"],
        "question": question,

        "basic_vector": {
            "retrieved_ids": basic_ids,
            "precision_at_k": precision_at_k(
                basic_ids, relevant_ids, TOP_K
            ),
            "recall_at_k": recall_at_k(
                basic_ids, relevant_ids, TOP_K
            ),
            "mrr": reciprocal_rank(
                basic_ids[:TOP_K], relevant_ids
            )
        },

        "advanced_retrieval": {
            "retrieved_ids": advanced_ids,
            "precision_at_k": precision_at_k(
                advanced_ids, relevant_ids, TOP_K
            ),
            "recall_at_k": recall_at_k(
                advanced_ids, relevant_ids, TOP_K
            ),
            "mrr": reciprocal_rank(
                advanced_ids[:TOP_K], relevant_ids
            )
        }
    }


def calculate_averages(question_results):
    """
    Calculate macro averages across answerable questions.
    """

    approaches = [
        "basic_vector",
        "advanced_retrieval"
    ]

    summary = {}

    for approach in approaches:
        summary[approach] = {}

        for metric in [
            "precision_at_k",
            "recall_at_k",
            "mrr"
        ]:
            values = [
                result[approach][metric]
                for result in question_results
                if result[approach][metric] is not None
            ]

            summary[approach][metric] = (
                mean(values) if values else None
            )

    return summary


def run_evaluation():
    dataset = load_dataset()

    answerable_questions = [
        item for item in dataset
        if item["answerable"]
    ]

    if not answerable_questions:
        raise ValueError("No answerable questions in evaluation dataset.")

    for item in answerable_questions:
        if not item.get("relevant_chunk_ids"):
            raise ValueError(
                f"Question {item['id']} has no annotated relevant chunk IDs."
            )

    basic_retriever, advanced_retriever = get_retrievers()
    stored_ids = get_stored_chunk_ids()

    question_results = []

    for index, item in enumerate(answerable_questions, start=1):
        print(
            f"\nEvaluating question {index}/"
            f"{len(answerable_questions)}: {item['id']}"
        )

        result = evaluate_question(
            item,
            basic_retriever,
            advanced_retriever,
            stored_ids
        )

        question_results.append(result)

    summary = calculate_averages(question_results)

    report = {
        "top_k": TOP_K,
        "total_questions": len(dataset),
        "evaluated_answerable_questions": len(answerable_questions),
        "excluded_unanswerable_questions": (
            len(dataset) - len(answerable_questions)
        ),
        "summary": summary,
        "question_results": question_results
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== EVALUATION SUMMARY ==========")

    for approach, metrics in summary.items():
        print(f"\n{approach.upper()}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}" if value is not None else f"{metric}: N/A")

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_evaluation()
