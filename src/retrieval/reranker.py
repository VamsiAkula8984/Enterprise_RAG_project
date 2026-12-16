
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Load the model only once per Python process
_cross_encoder = None


def get_cross_encoder():

    global _cross_encoder

    # this loop downlaods the model and cache is stored locally for reuse.
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(
            MODEL_NAME,
            max_length=512
        )

    return _cross_encoder


def rerank_documents(
    query,
    documents,
    top_n=5,
    return_scores=False
):

    if not documents:
        return []

    cross_encoder = get_cross_encoder()

    # Create query-document pairs
    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    # Calculate relevance scores
    scores = cross_encoder.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    # Combine documents with their scores
    ranked_results = sorted(
        zip(documents, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    # Retain only the top N documents
    ranked_results = ranked_results[:top_n]

    if return_scores:
        return [
            (doc, float(score))
            for doc, score in ranked_results
        ]

    return [
        doc
        for doc, score in ranked_results
    ]
