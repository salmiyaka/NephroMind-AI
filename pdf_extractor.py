
from pathlib import Path
from pypdf import PdfReader

# Project directory
BASE_DIR = Path(__file__).resolve().parents[2]

# PDF file location
PDF_PATH = (
    BASE_DIR
    / "data"
    / "medical_documents"
    / "KDIGO-2024-CKD-Guideline.pdf"
)

# Check whether the PDF exists
if not PDF_PATH.exists():
    raise FileNotFoundError(
        f"PDF not found: {PDF_PATH}"
    )

# Read PDF
reader = PdfReader(str(PDF_PATH))

print("PDF loaded successfully!")
print("Total pages:", len(reader.pages))

# Extract text page by page
all_pages = []

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text()

    if text:
        all_pages.append({
            "page": page_number,
            "text": text
        })

print("Text extraction completed!")

# Display first page text
if all_pages:
    print("\nFIRST PAGE EXTRACTED TEXT:\n")
    print(all_pages[0]["text"][:2000])

# Save extracted text
output_path = (
    BASE_DIR
    / "data"
    / "processed"
    / "kdigo_extracted_text.txt"
)

with open(output_path, "w", encoding="utf-8") as file:
    for item in all_pages:
        file.write(
            f"\n\n--- PAGE {item['page']} ---\n\n"
        )
        file.write(item["text"])

print("\nExtracted text saved successfully!")
print("Saved at:", output_path)
