
import sys
import os
import asyncio
import hmac
from pathlib import Path

import chainlit as cl
from dotenv import load_dotenv
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RAG_DIR = BASE_DIR / "src" / "rag"
DB_PATH = BASE_DIR / "data" / "chat_history.db"

load_dotenv(BASE_DIR / ".env")

sys.path.insert(0, str(RAG_DIR))

from answer_generator import generate_answer


# --------------------------------------------------
# LOGIN CONFIGURATION
# --------------------------------------------------

LOGIN_USERNAME = os.getenv("NEPHROMIND_LOGIN_USERNAME")
LOGIN_PASSWORD = os.getenv("NEPHROMIND_LOGIN_PASSWORD")

if not LOGIN_USERNAME or not LOGIN_PASSWORD:
    raise ValueError(
        "Login credentials are missing. "
        "Check NEPHROMIND_LOGIN_USERNAME and "
        "NEPHROMIND_LOGIN_PASSWORD in your .env file."
    )

if not os.getenv("CHAINLIT_AUTH_SECRET"):
    raise ValueError(
        "CHAINLIT_AUTH_SECRET is missing from your .env file."
    )


# --------------------------------------------------
# CHAINLIT AUTHENTICATION
# --------------------------------------------------

@cl.password_auth_callback
async def authenticate(username: str, password: str):

    username_valid = hmac.compare_digest(
        username,
        LOGIN_USERNAME
    )

    password_valid = hmac.compare_digest(
        password,
        LOGIN_PASSWORD
    )

    if username_valid and password_valid:
        return cl.User(identifier=username)

    return None


# --------------------------------------------------
# SQLITE CHAT HISTORY
# --------------------------------------------------

@cl.data_layer
def get_data_layer():

    database_url = (
        "sqlite+aiosqlite:///"
        + DB_PATH.as_posix()
    )

    return SQLAlchemyDataLayer(
        conninfo=database_url,
        show_logger=True
    )


# --------------------------------------------------
# CHAT START
# --------------------------------------------------

@cl.on_chat_start
async def start():

    await cl.Message(
        content=(
            "# Welcome to NephroMind AI\n\n"
            "Your CKD Medical Knowledge Assistant.\n\n"
            "Ask questions about chronic kidney disease "
            "based on the KDIGO 2024 CKD Guideline.\n\n"
            "**Note:** This assistant is designed for "
            "educational and research purposes only. "
            "It does not provide medical diagnosis "
            "or treatment advice."
        )
    ).send()


# --------------------------------------------------
# HANDLE USER QUESTIONS
# --------------------------------------------------

@cl.on_message
async def main(message: cl.Message):

    question = message.content.strip()

    if not question:
        await cl.Message(
            content="Please enter a question."
        ).send()
        return

    thinking_message = cl.Message(
        content="Retrieving medical information..."
    )

    await thinking_message.send()

    try:

        generated_answer, verification = await asyncio.to_thread(
            generate_answer,
            question
        )

        if generated_answer is None or verification is None:

            thinking_message.content = (
                "I could not retrieve relevant information "
                "from the medical knowledge base."
            )

            await thinking_message.update()
            return

        # --------------------------------------------------
        # DISPLAY MEDICAL ANSWER
        # --------------------------------------------------

        verified_answer = verification["verified_answer"]

        thinking_message.content = verified_answer

        await thinking_message.update()

        # --------------------------------------------------
        # CITATION VERIFICATION
        # --------------------------------------------------

        if verification["all_citations_valid"]:
            citation_status = "PASSED"

        elif not verification["has_citations"]:
            citation_status = "NO CITATIONS FOUND"

        else:
            citation_status = "FAILED"

        # --------------------------------------------------
        # EVIDENCE VERIFICATION
        # --------------------------------------------------

        if verification["evidence_supported"]:
            evidence_status = "PASSED"

        else:
            evidence_status = "REVIEW REQUIRED"

        # --------------------------------------------------
        # BUILD EVIDENCE DETAILS
        # --------------------------------------------------

        evidence_details = []

        for item in verification["evidence_results"]:

            evidence_details.append(
                f"- **{item['source']}** | "
                f"Page {item['page']} | "
                f"Score: {item['score']} | "
                f"Status: {item['status']}"
            )

        evidence_text = "\n".join(evidence_details)

        if not evidence_text:
            evidence_text = "No evidence results available."

        # --------------------------------------------------
        # SOURCE VERIFICATION
        # --------------------------------------------------

        verification_text = (
            f"**Citation reference check:** {citation_status}\n\n"
            f"**Evidence verification:** {evidence_status}\n\n"
            "### Evidence Details\n\n"
            f"{evidence_text}\n\n"
            "---\n\n"
            "*Keyword coverage is a preliminary relevance check, "
            "not proof of factual or medical accuracy.*"
        )

        async with cl.Step(
            name="Source Verification",
            type="tool"
        ) as step:

            step.output = verification_text

    except Exception as error:

        thinking_message.content = (
            "An error occurred while generating the answer.\n\n"
            f"Error: `{str(error)}`"
        )

        await thinking_message.update()
