
import json
import re
from pathlib import Path

import faiss
import numpy as np

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

FAISS_INDEX_PATH = PROCESSED_DIR / "kdigo_faiss_local.index"
METADATA_PATH = PROCESSED_DIR / "kdigo_metadata_local.json"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384

DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_K = 20

RRF_K = 60

FAISS_WEIGHT = 0.6
BM25_WEIGHT = 0.4


# --------------------------------------------------
# 2. GLOBAL VARIABLES
# --------------------------------------------------

embedding_model = None
faiss_index = None
metadata = None
bm25_model = None


# --------------------------------------------------
# 3. TEXT TOKENIZATION
# --------------------------------------------------

def tokenize_text(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


# --------------------------------------------------
# 4. LOAD RETRIEVAL COMPONENTS
# --------------------------------------------------

def load_retriever():

    global embedding_model
    global faiss_index
    global metadata
    global bm25_model

    if (
        embedding_model is not None
        and faiss_index is not None
        and metadata is not None
        and bm25_model is not None
    ):
        return

    print("Loading embedding model...")

    embedding_model = TextEmbedding(
        model_name=EMBEDDING_MODEL_NAME
    )

    print("Embedding model loaded successfully!")

    print("Loading FAISS index...")

    faiss_index = faiss.read_index(
        str(FAISS_INDEX_PATH)
    )

    print("FAISS index loaded successfully!")

    print("Loading metadata...")

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print("Metadata loaded successfully!")

    if faiss_index.d != EMBEDDING_DIMENSION:
        raise ValueError("FAISS embedding dimension mismatch!")

    if faiss_index.ntotal != len(metadata):
        raise ValueError("FAISS index and metadata count mismatch!")

    print("Building BM25 keyword index...")

    tokenized_documents = [
        tokenize_text(chunk["text"])
        for chunk in metadata
    ]

    bm25_model = BM25Okapi(tokenized_documents)

    print("BM25 index created successfully!")

    print(f"Total indexed documents: {len(metadata)}")


# --------------------------------------------------
# 5. FAISS SEMANTIC RETRIEVAL
# --------------------------------------------------

def retrieve_faiss(question, candidate_k=DEFAULT_CANDIDATE_K):

    query_embedding = np.array(
        list(
            embedding_model.query_embed([question])
        ),
        dtype="float32"
    )

    faiss.normalize_L2(query_embedding)

    scores, indices = faiss_index.search(
        query_embedding,
        min(candidate_k, faiss_index.ntotal)
    )

    results = []

    for rank, (score, index) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if index == -1:
            continue

        chunk = metadata[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "faiss_score": float(score),
            "faiss_rank": rank
        })

    return results


# --------------------------------------------------
# 6. BM25 KEYWORD RETRIEVAL
# --------------------------------------------------

def retrieve_bm25(question, candidate_k=DEFAULT_CANDIDATE_K):

    query_tokens = tokenize_text(question)

    scores = bm25_model.get_scores(query_tokens)

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    for rank, index in enumerate(
        ranked_indices[:candidate_k],
        start=1
    ):

        score = float(scores[index])

        # Ignore documents without keyword matches
        if score <= 0:
            continue

        chunk = metadata[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "bm25_score": score,
            "bm25_rank": rank
        })

    return results


# --------------------------------------------------
# 7. WEIGHTED RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(
    faiss_results,
    bm25_results,
    top_k=DEFAULT_TOP_K
):

    combined_results = {}

    # FAISS contribution
    for document in faiss_results:

        chunk_id = document["chunk_id"]

        combined_results[chunk_id] = {
            **document,

            "rrf_score": (
                FAISS_WEIGHT /
                (RRF_K + document["faiss_rank"])
            )
        }

    # BM25 contribution
    for document in bm25_results:

        chunk_id = document["chunk_id"]

        bm25_contribution = (
            BM25_WEIGHT /
            (RRF_K + document["bm25_rank"])
        )

        if chunk_id in combined_results:

            combined_results[chunk_id]["rrf_score"] += (
                bm25_contribution
            )

            combined_results[chunk_id]["bm25_rank"] = (
                document["bm25_rank"]
            )

            combined_results[chunk_id]["bm25_score"] = (
                document["bm25_score"]
            )

        else:

            combined_results[chunk_id] = {
                **document,
                "rrf_score": bm25_contribution,
                "faiss_rank": None,
                "faiss_score": 0
            }

    ranked_results = sorted(
        combined_results.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]


# --------------------------------------------------
# 8. MAIN RETRIEVAL FUNCTION
# --------------------------------------------------

def retrieve_documents(
    question,
    top_k=DEFAULT_TOP_K,
    candidate_k=DEFAULT_CANDIDATE_K
):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty!")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive!")

    load_retriever()

    print("\nRunning FAISS retrieval...")

    faiss_results = retrieve_faiss(
        question,
        candidate_k
    )

    print("\nRunning BM25 retrieval...")

    bm25_results = retrieve_bm25(
        question,
        candidate_k
    )

    print("\nCombining results using Weighted RRF...")

    final_results = reciprocal_rank_fusion(
        faiss_results,
        bm25_results,
        top_k
    )

    return final_results


# --------------------------------------------------
# 9. TEST RETRIEVAL PIPELINE
# --------------------------------------------------

if __name__ == "__main__":

    print("\nNEPHROMIND AI - WEIGHTED HYBRID RETRIEVAL")
    print("-----------------------------------------")

    question = input(
        "\nEnter your CKD-related question: "
    ).strip()

    if not question:
        print("Please enter a valid question.")

    else:

        load_retriever()

        print("\nRunning FAISS retrieval...")

        faiss_results = retrieve_faiss(question)

        print("\nRunning BM25 retrieval...")

        bm25_results = retrieve_bm25(question)

        print("\nCombining results using Weighted RRF...")

        final_results = reciprocal_rank_fusion(
            faiss_results,
            bm25_results,
            top_k=DEFAULT_TOP_K
        )

        print("\nWEIGHTED HYBRID RETRIEVAL RESULTS")
        print("=================================")

        print(
            f"\nFAISS Weight: {FAISS_WEIGHT}"
            f"\nBM25 Weight: {BM25_WEIGHT}"
        )

        for rank, result in enumerate(
            final_results,
            start=1
        ):

            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Page: {result['page']}")

            print(
                f"FAISS Rank: {result.get('faiss_rank', 'Not retrieved')}"
            )

            print(
                f"BM25 Rank: {result.get('bm25_rank', 'Not retrieved')}"
            )

            print(
                f"FAISS Similarity: {result.get('faiss_score', 0):.4f}"
            )

            print(
                f"BM25 Score: {result.get('bm25_score', 0):.4f}"
            )

            print(
                f"Weighted RRF Score: {result['rrf_score']:.6f}"
            )

            print("Content:")
            print(result["text"])
            print("-" * 60)
