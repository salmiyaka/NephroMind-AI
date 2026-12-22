
from pathlib import Path
import json
import hashlib
import shutil

import numpy as np
import faiss
from fastembed import TextEmbedding

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

CHUNKS_PATH = DATA_DIR / "kdigo_chunks.json"

# Separate checkpoint for improved chunks
CHECKPOINT_PATH = DATA_DIR / "fastembed_checkpoint_v2.npy"
CHECKPOINT_INFO_PATH = DATA_DIR / "fastembed_checkpoint_v2.json"

INDEX_PATH = DATA_DIR / "kdigo_faiss_local.index"
METADATA_PATH = DATA_DIR / "kdigo_metadata_local.json"

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32
EMBEDDING_DIMENSION = 384

# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

print("\nLoading improved document chunks...")

if not CHUNKS_PATH.exists():
    raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")

with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
    chunks = json.load(file)

valid_chunks = [
    chunk for chunk in chunks
    if chunk.get("text", "").strip()
]

total_chunks = len(valid_chunks)

print("Total valid chunks:", total_chunks)

if total_chunks == 0:
    raise ValueError("No valid chunks found!")

# --------------------------------------------------
# CREATE DATASET FINGERPRINT
# --------------------------------------------------

# This identifies the exact chunk content and page metadata.
dataset_content = json.dumps(
    [
        {
            "page": chunk["page"],
            "text": chunk["text"]
        }
        for chunk in valid_chunks
    ],
    sort_keys=True,
    ensure_ascii=False
)

dataset_fingerprint = hashlib.sha256(
    dataset_content.encode("utf-8")
).hexdigest()

print("Dataset fingerprint:", dataset_fingerprint[:16])

# --------------------------------------------------
# LOAD LOCAL EMBEDDING MODEL
# --------------------------------------------------

print("\nLoading FastEmbed model...")
print("Model:", MODEL_NAME)

embedding_model = TextEmbedding(model_name=MODEL_NAME)

print("Embedding model loaded successfully!")

# --------------------------------------------------
# CHECKPOINT / RESUME
# --------------------------------------------------

processed_chunks = 0

embeddings = np.empty(
    (0, EMBEDDING_DIMENSION),
    dtype=np.float32
)

if CHECKPOINT_PATH.exists() and CHECKPOINT_INFO_PATH.exists():

    with open(CHECKPOINT_INFO_PATH, "r", encoding="utf-8") as file:
        checkpoint_info = json.load(file)

    checkpoint_matches = (
        checkpoint_info.get("model") == MODEL_NAME
        and checkpoint_info.get("fingerprint") == dataset_fingerprint
        and checkpoint_info.get("dimension") == EMBEDDING_DIMENSION
    )

    if checkpoint_matches:

        saved_embeddings = np.load(CHECKPOINT_PATH)

        if (
            saved_embeddings.ndim == 2
            and saved_embeddings.shape[1] == EMBEDDING_DIMENSION
        ):

            processed_chunks = min(
                int(checkpoint_info.get("processed_chunks", 0)),
                total_chunks,
                len(saved_embeddings)
            )

            embeddings = saved_embeddings[
                :processed_chunks
            ].astype(np.float32)

            print(
                f"\nResuming from checkpoint: "
                f"{processed_chunks}/{total_chunks}"
            )

        else:
            print("\nInvalid checkpoint. Starting fresh.")

    else:
        print("\nOld checkpoint does not match improved chunks.")
        print("Starting fresh embedding generation.")

else:
    print("\nNo matching checkpoint found.")
    print("Starting fresh embedding generation.")

# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

print("\nStarting local embedding generation...")

total_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE

for start in range(processed_chunks, total_chunks, BATCH_SIZE):

    end = min(start + BATCH_SIZE, total_chunks)

    batch_chunks = valid_chunks[start:end]

    batch_texts = [
        chunk["text"] for chunk in batch_chunks
    ]

    batch_number = (start // BATCH_SIZE) + 1

    print(f"\nProcessing batch {batch_number}/{total_batches}")

    batch_embeddings = np.array(
        list(embedding_model.embed(batch_texts)),
        dtype=np.float32
    )

    expected_shape = (
        len(batch_texts),
        EMBEDDING_DIMENSION
    )

    if batch_embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embedding shape: {batch_embeddings.shape}"
        )

    embeddings = np.vstack((embeddings, batch_embeddings))

    processed_chunks = end

    # Save checkpoint after each batch
    np.save(CHECKPOINT_PATH, embeddings)

    checkpoint_info = {
        "model": MODEL_NAME,
        "dimension": EMBEDDING_DIMENSION,
        "total_chunks": total_chunks,
        "processed_chunks": processed_chunks,
        "fingerprint": dataset_fingerprint
    }

    with open(
        CHECKPOINT_INFO_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(checkpoint_info, file, indent=4)

    print(f"Checkpoint saved: {processed_chunks}/{total_chunks}")

# --------------------------------------------------
# VERIFY ALL EMBEDDINGS
# --------------------------------------------------

if embeddings.shape != (
    total_chunks,
    EMBEDDING_DIMENSION
):
    raise ValueError(
        f"Embedding count mismatch: {embeddings.shape}"
    )

print("\nAll embeddings generated successfully!")

# --------------------------------------------------
# BACKUP PREVIOUS INDEX AND METADATA
# --------------------------------------------------

if INDEX_PATH.exists():
    shutil.copy2(
        INDEX_PATH,
        DATA_DIR / "kdigo_faiss_local_old.index"
    )

if METADATA_PATH.exists():
    shutil.copy2(
        METADATA_PATH,
        DATA_DIR / "kdigo_metadata_local_old.json"
    )

# --------------------------------------------------
# CREATE FAISS INDEX
# --------------------------------------------------

print("\nBuilding new FAISS index...")

# Normalize embeddings for cosine similarity
normalized_embeddings = embeddings.copy()

faiss.normalize_L2(normalized_embeddings)

index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)

index.add(normalized_embeddings)

faiss.write_index(index, str(INDEX_PATH))

# --------------------------------------------------
# SAVE METADATA
# --------------------------------------------------

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(valid_chunks, file, indent=4, ensure_ascii=False)

# --------------------------------------------------
# FINAL VERIFICATION
# --------------------------------------------------

saved_index = faiss.read_index(str(INDEX_PATH))

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    saved_metadata = json.load(file)

if saved_index.ntotal != len(saved_metadata):
    raise ValueError("FAISS index and metadata count mismatch!")

print("\n" + "=" * 45)
print("IMPROVED EMBEDDING GENERATION COMPLETED")
print("=" * 45)

print("Embedding model:", MODEL_NAME)
print("Total chunks:", total_chunks)
print("Embedding dimensions:", EMBEDDING_DIMENSION)
print("FAISS index vectors:", saved_index.ntotal)
print("Metadata records:", len(saved_metadata))

print("\nFAISS index saved at:")
print(INDEX_PATH)

print("\nMetadata saved at:")
print(METADATA_PATH)

print("\nNew checkpoint saved at:")
print(CHECKPOINT_PATH)
