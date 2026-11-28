"""Construct the only draft form that can be verified without semantic inference."""
import re
from typing import Any


def extractive_draft(source: dict[str, Any]) -> dict[str, Any] | None:
    doc_id = source.get("doc_id")
    text = source.get("text")
    if not isinstance(doc_id, str) or not doc_id or not isinstance(text, str):
        return None
    text = " ".join(text.split())
    match = re.search(r"(?:^|\s)##\s+Resolution\b[:\s]*(.*?)(?=\s##\s|\Z)", text, re.I)
    if not match or not match.group(1).strip():
        return None
    excerpt = match.group(1).strip()
    sections = re.findall(r"(?:^|\s)##\s+Notes\b[:\s]*(.*?)(?=\s##\s|\Z)", text, re.I)
    notes = " ".join(section.strip() for section in sections if section.strip())
    note_text = f"Note: {notes} " if notes else ""
    answer = (
        "Thanks for reaching out. I'm sorry you're running into this. "
        f"Based on our approved guidance, please try these steps: {excerpt} "
        f"{note_text}"
        "If the issue continues, please share what you observed so the support team can review it. "
        f"This is an automated draft for review. (Source: {doc_id})."
    )
    return {"answer": answer, "citations": [doc_id], "method": "extractive_fallback"}
