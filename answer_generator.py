
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from retriever import retrieve_documents
from citation_verifier import verify_citations


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError(
        "Gemini API key not found. Check your .env file."
    )

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# GEMINI ANSWER GENERATION
# --------------------------------------------------

def generate_gemini_response(prompt, max_retries=3):

    for attempt in range(max_retries):

        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as error:

            error_message = str(error).lower()

            retry_errors = [
                "503",
                "unavailable",
                "429",
                "resource_exhausted",
                "500",
                "internal",
                "timeout",
                "deadline exceeded"
            ]

            should_retry = any(
                message in error_message
                for message in retry_errors
            )

            if should_retry and attempt < max_retries - 1:

                wait_time = 5 * (attempt + 1)

                print(
                    f"\nGemini temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise


# --------------------------------------------------
# BUILD RAG PROMPT
# --------------------------------------------------

def build_prompt(question, retrieved_chunks):

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):

        source_label = f"S{i}"

        context_parts.append(
            f"Source Label: [{source_label}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    allowed_sources = ", ".join(
        f"[S{i}]"
        for i in range(1, len(retrieved_chunks) + 1)
    )

    prompt = f"""
You are NephroMind AI, an educational assistant
specializing in Chronic Kidney Disease (CKD).

Answer the user's question using ONLY the supplied
medical reference context.

USER QUESTION:
{question}

MEDICAL REFERENCE CONTEXT:
{context}

INSTRUCTIONS:

1. Give a clear, accurate, and easy-to-understand answer.

2. Use only information supported by the supplied context.

3. Add source labels to the relevant statements.

4. You may cite only these source labels:
   {allowed_sources}

5. Never invent source labels.

6. Do not generate chunk IDs, document IDs,
   or page numbers.

7. If the context does not contain enough information,
   clearly state that the available reference material
   is insufficient to answer the question.

8. Do not guess or introduce unsupported medical facts.

9. Do not provide personal diagnosis or treatment advice.

10. Keep the answer organized using short paragraphs
    or bullet points where appropriate.

11. This system is for educational and research purposes,
    not a replacement for professional medical advice.

Return only the answer with source labels.
"""

    return prompt


# --------------------------------------------------
# COMPLETE RAG ANSWER PIPELINE
# --------------------------------------------------

def generate_answer(question):

    print("\nRetrieving relevant medical information...")

    retrieved_chunks = retrieve_documents(question)

    if not retrieved_chunks:
        print("\nNo relevant medical documents were retrieved.")
        return None, None

    print(
        f"\nRetrieved {len(retrieved_chunks)} relevant chunks."
    )

    prompt = build_prompt(
        question,
        retrieved_chunks
    )

    print("\nGenerating answer using Gemini...")

    generated_answer = generate_gemini_response(prompt)

    print("\nVerifying source citations...")

    verification = verify_citations(
        generated_answer,
        retrieved_chunks
    )

    return generated_answer, verification


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    print("\nNEPHROMIND AI - VERIFIED ANSWER GENERATION")
    print("------------------------------------------")

    question = input(
        "\nEnter your CKD-related question: "
    ).strip()

    if not question:
        print("\nPlease enter a question.")
        raise SystemExit

    try:

        answer, verification = generate_answer(question)

        if answer is None:
            raise SystemExit

        # ------------------------------------------
        # GENERATED ANSWER
        # ------------------------------------------

        print("\nGENERATED AI ANSWER")
        print("===================")

        print(verification["verified_answer"])

        # ------------------------------------------
        # CITATION VERIFICATION
        # ------------------------------------------

        print("\nCITATION VERIFICATION")
        print("---------------------")

        print(
            "Valid source labels:",
            verification["valid_sources"]
        )

        print(
            "Invalid source labels:",
            verification["invalid_sources"]
        )

        if verification["all_citations_valid"]:

            print("Citation reference check: PASSED")

        elif not verification["has_citations"]:

            print(
                "Citation reference check: "
                "WARNING - No citations found"
            )

        else:

            print("Citation reference check: FAILED")

        # ------------------------------------------
        # EVIDENCE VERIFICATION
        # ------------------------------------------

        print("\nEVIDENCE VERIFICATION")
        print("---------------------")

        if verification["evidence_results"]:

            for item in verification["evidence_results"]:

                print(
                    f"{item['source']} | "
                    f"Page {item['page']} | "
                    f"Score: {item['score']} | "
                    f"Status: {item['status']}"
                )

                print(
                    "Matched keywords:",
                    item["matched_keywords"]
                )

                print(
                    "Missing keywords:",
                    item["missing_keywords"]
                )

                print()

        else:

            print("No citation evidence results available.")

        if verification["evidence_supported"]:

            print("Evidence verification: PASSED")

        else:

            print("Evidence verification: REVIEW REQUIRED")

        print(
            "\nNote: Keyword coverage is a preliminary "
            "relevance check, not proof of factual or "
            "medical accuracy."
        )

    except Exception as error:

        print("\nERROR")
        print("-----")
        print(error)
