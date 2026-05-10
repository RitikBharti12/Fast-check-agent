from __future__ import annotations

import re


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sentences(text: str) -> list[str]:
    try:
        import spacy

        try:
            nlp = spacy.load("en_core_web_sm", disable=["tagger", "ner", "lemmatizer"])
        except OSError:
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
        return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]
    except Exception:
        pattern = r"(?<=[.!?])\s+(?=[A-Z0-9\"'])"
        return [part.strip() for part in re.split(pattern, text) if part.strip()]


def chunk_text(text: str, max_chars: int = 7000) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
        else:
            if current:
                chunks.append(current)
            current = paragraph[:max_chars]
    if current:
        chunks.append(current)
    return chunks


def truncate(text: str, limit: int = 1200) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
