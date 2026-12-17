
def precision_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Fraction of the top-k retrieved chunks that are relevant.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    retrieved = retrieved_ids[:k]

    relevant = set(relevant_ids)

    relevant_retrieved = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant
    )

    return relevant_retrieved / len(retrieved)


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Fraction of all relevant chunks found in the top-k results.
    """
    relevant = set(relevant_ids)

    retrieved = retrieved_ids[:k]

    relevant_retrieved = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant
    )

    return relevant_retrieved / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Reciprocal rank of the first relevant retrieved chunk.
    """
    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return 1 / rank

    return 0.0
