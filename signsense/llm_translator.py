"""Optional LLM translation layer, served by vLLM (OpenAI-compatible API).

The LLM only produces gloss words; rendering still uses the dictionary. Any
error or timeout falls back to the rule-based dictionary, so a slow or crashed
model server never breaks the demo.
"""

from __future__ import annotations

import logging
import re

import httpx

from .gloss_dictionary import SIGN_LEXICON, english_to_gloss

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You translate English into American Sign Language (ASL) gloss. "
    "Reply with ONLY the gloss: uppercase words separated by spaces. "
    "Drop articles and forms of 'to be'. Put time words first and question words last. "
    "Use these glosses when they fit: {vocab}. "
    "For names or words with no sign, write fs-WORD to fingerspell."
)


class LLMTranslator:
    def __init__(self, base_url: str, model: str, timeout: float = 4.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.Client(timeout=timeout)

    def translate(self, text: str) -> tuple[list[str], str]:
        """Return (gloss, engine) where engine is "llm" or "dictionary"."""
        try:
            resp = self.client.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": 64,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT.format(vocab=", ".join(SIGN_LEXICON))},
                        {"role": "user", "content": text},
                    ],
                },
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            gloss = parse_gloss(content)
            if gloss:
                return gloss, "llm"
        except Exception as exc:  # noqa: BLE001 - any failure means fall back
            log.warning("LLM translation failed, using dictionary: %s", exc)
        return english_to_gloss(text), "dictionary"


def parse_gloss(content: str) -> list[str]:
    gloss = []
    for raw in content.strip().splitlines()[0].split() if content.strip() else []:
        word = re.sub(r"[^A-Za-z0-9\-]", "", raw)
        if not word:
            continue
        if word.lower().startswith("fs-"):
            gloss.append("FS:" + word[3:].upper().replace("-", ""))
        else:
            word = word.upper()
            gloss.append(word if word in SIGN_LEXICON else "FS:" + word.replace("-", ""))
    return gloss
