
import re


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an",
    "and", "or", "of", "to", "in", "for", "with",
    "on", "by", "from", "as", "at", "this", "that",
    "these", "those", "it", "its", "can", "may",
    "be", "been", "being", "which", "who", "what",
    "how", "why", "also", "such", "than", "their",
    "they", "them", "has", "have", "had", "do",
    "does", "did", "using", "used", "use", "more",
    "most", "very", "some", "many", "other"
}

MATCH_THRESHOLD = 0.50
REVIEW_THRESHOLD = 0.20

CITATION_PATTERN = r"\[(S\d+(?:\s*,\s*S\d+)*)\]"


# --------------------------------------------------
# KEYWORD EXTRACTION
# --------------------------------------------------

def extract_keywords(text):

    words = re.findall(
        r"\b[a-zA-Z]{3,}\b",
        text.lower()
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS
    }


# --------------------------------------------------
# EVIDENCE COVERAGE CHECK
# --------------------------------------------------

def check_evidence(statement, source_text):

    statement_keywords = extract_keywords(statement)
    source_keywords = extract_keywords(source_text)

    if not statement_keywords:
        return {
            "score": 0.0,
            "status": "NO EVIDENCE",
            "matched_keywords": [],
            "missing_keywords": []
        }

    matched_keywords = sorted(
        statement_keywords.intersection(source_keywords)
    )

    missing_keywords = sorted(
        statement_keywords.difference(source_keywords)
    )

    score = (
        len(matched_keywords) / len(statement_keywords)
    )

    if score >= MATCH_THRESHOLD:
        status = "MATCH"

    elif score >= REVIEW_THRESHOLD:
        status = "REVIEW"

    else:
        status = "NO EVIDENCE"

    return {
        "score": round(score, 3),
        "status": status,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords
    }


# --------------------------------------------------
# EXTRACT STATEMENT BEFORE CITATION
# --------------------------------------------------


def extract_statement(answer, citation_position):

    # Get all text before the current citation
    preceding_text = answer[:citation_position]

    # Remove earlier source labels from the extracted text
    preceding_text = re.sub(
        r"\[S\d+(?:\s*,\s*S\d+)*\]",
        "",
        preceding_text
    )

    # Identify the beginning of the current sentence
    sentence_parts = re.split(
        r"(?<=[.!?])\s+|\n+",
        preceding_text
    )

    statement = sentence_parts[-1].strip()

    # Remove Markdown bullet and heading characters
    statement = re.sub(
        r"^[\s*#\-]+",
        "",
        statement
    )

    return statement.strip()



# --------------------------------------------------
# FORMAT PAGE CITATIONS
# --------------------------------------------------

def format_page_citation(pages):

    unique_pages = sorted(set(pages))

    if not unique_pages:
        return "[UNVERIFIED SOURCE REMOVED]"

    if len(unique_pages) == 1:
        return (
            f"[KDIGO 2024 CKD Guideline, "
            f"Page {unique_pages[0]}]"
        )

    page_numbers = ", ".join(
        str(page) for page in unique_pages
    )

    return (
        f"[KDIGO 2024 CKD Guideline, "
        f"Pages {page_numbers}]"
    )


# --------------------------------------------------
# CITATION VERIFICATION
# --------------------------------------------------

def verify_citations(answer, retrieved_chunks):

    source_map = {}

    for i, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        source_label = f"S{i}"

        source_map[source_label] = {
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"]
        }

    matches = list(
        re.finditer(CITATION_PATTERN, answer)
    )

    valid_sources = []
    invalid_sources = []
    evidence_results = []

    verified_answer = answer

    for match in reversed(matches):

        labels = re.findall(
            r"S\d+",
            match.group(1)
        )

        statement = extract_statement(
            answer,
            match.start()
        )

        valid_pages = []

        for label in labels:

            if label not in source_map:
                invalid_sources.append(label)
                continue

            valid_sources.append(label)

            source = source_map[label]

            valid_pages.append(source["page"])

            evidence = check_evidence(
                statement,
                source["text"]
            )

            evidence_results.append({
                "source": label,
                "page": source["page"],
                "score": evidence["score"],
                "status": evidence["status"],
                "matched_keywords": evidence["matched_keywords"],
                "missing_keywords": evidence["missing_keywords"]
            })

        replacement = format_page_citation(
            valid_pages
        )

        verified_answer = (
            verified_answer[:match.start()]
            + replacement
            + verified_answer[match.end():]
        )

    valid_sources = list(dict.fromkeys(valid_sources))
    invalid_sources = list(dict.fromkeys(invalid_sources))

    evidence_supported = (
        len(evidence_results) > 0
        and all(
            item["status"] == "MATCH"
            for item in evidence_results
        )
    )

    verification_result = {
        "has_citations": len(matches) > 0,
        "valid_sources": valid_sources,
        "invalid_sources": invalid_sources,
        "all_citations_valid": (
            len(matches) > 0
            and len(invalid_sources) == 0
        ),
        "evidence_results": evidence_results,
        "evidence_supported": evidence_supported,
        "verified_answer": verified_answer,
        "source_map": source_map
    }

    return verification_result
