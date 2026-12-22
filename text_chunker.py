
from pathlib import Path
import re
import json
import shutil

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "kdigo_extracted_text.txt"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "kdigo_chunks.json"
)

BACKUP_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "kdigo_chunks_old.json"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def split_long_sentence(sentence):
    """Split unusually long sentences without breaking words."""

    words = sentence.split()
    pieces = []
    current = ""

    for word in words:
        if len(current) + len(word) + 1 <= CHUNK_SIZE:
            current = f"{current} {word}".strip()
        else:
            if current:
                pieces.append(current)
            current = word

    if current:
        pieces.append(current)

    return pieces


def create_chunks(page_text, page_number):
    """Create chunks using sentence boundaries."""

    paragraphs = re.split(r"\n\s*\n", page_text)

    sentences = []

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if not paragraph:
            continue

        parts = re.split(r"(?<=[.!?])\s+", paragraph)

        for sentence in parts:
            sentence = sentence.strip()

            if not sentence:
                continue

            if len(sentence) > CHUNK_SIZE:
                sentences.extend(split_long_sentence(sentence))
            else:
                sentences.append(sentence)

    page_chunks = []
    current_sentences = []
    current_length = 0

    for sentence in sentences:

        sentence_length = len(sentence)

        if current_sentences and (
            current_length + sentence_length + 1 > CHUNK_SIZE
        ):
            chunk_text = " ".join(current_sentences)

            page_chunks.append({
                "page": page_number,
                "text": chunk_text
            })

            # Retain recent sentences for context overlap.
            overlap_sentences = []
            overlap_length = 0

            for previous_sentence in reversed(current_sentences):
                if overlap_length + len(previous_sentence) > CHUNK_OVERLAP:
                    break

                overlap_sentences.insert(0, previous_sentence)
                overlap_length += len(previous_sentence) + 1

            current_sentences = overlap_sentences
            current_length = len(" ".join(current_sentences))

        current_sentences.append(sentence)
        current_length += sentence_length + 1

    if current_sentences:
        page_chunks.append({
            "page": page_number,
            "text": " ".join(current_sentences)
        })

    return page_chunks


if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Extracted text file not found: {INPUT_PATH}"
    )

# Keep a backup of the previous chunks.
if OUTPUT_PATH.exists():
    shutil.copy2(OUTPUT_PATH, BACKUP_PATH)
    print("Previous chunks backed up successfully.")

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    document_text = file.read()

pages = re.split(r"--- PAGE (\d+) ---", document_text)

all_chunks = []

for i in range(1, len(pages), 2):

    page_number = int(pages[i])
    page_text = pages[i + 1].strip()

    if not page_text:
        continue

    page_chunks = create_chunks(page_text, page_number)

    all_chunks.extend(page_chunks)

# Assign unique chunk IDs.
for index, chunk in enumerate(all_chunks, start=1):
    chunk["chunk_id"] = index

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, indent=4, ensure_ascii=False)

print("\nIMPROVED CHUNKING COMPLETED!")
print("----------------------------")
print("Total chunks:", len(all_chunks))
print("Target chunk size:", CHUNK_SIZE)
print("Target overlap:", CHUNK_OVERLAP)

if all_chunks:
    lengths = [len(chunk["text"]) for chunk in all_chunks]

    print("Average chunk length:", round(sum(lengths) / len(lengths)))
    print("Shortest chunk:", min(lengths))
    print("Longest chunk:", max(lengths))

    print("\nFIRST IMPROVED CHUNK:")
    print(all_chunks[0]["text"][:500])

print("\nSaved at:", OUTPUT_PATH)
