"""The one-method LLM interface and its Gemini implementation."""

import time
from typing import Protocol

from google import genai
from google.genai import errors, types

RATE_LIMIT_WAIT_SECONDS = 10


class LLMError(Exception):
    """Network, 5xx, or a rate limit that outlasted one retry."""


class LLMRefusal(LLMError):
    """The provider returned no text (e.g. blocked by a safety filter)."""


class LLMClient(Protocol):
    def generate(self, system: str, user: str) -> str:
        """Return the model's raw text (expected to be JSON)."""
        ...


class GeminiLLM:
    def __init__(self, client: genai.Client, model: str):
        self.client = client
        self.model = model

    def generate(self, system: str, user: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",   # ask for JSON; citations.py still validates it
        )
        resp = self._call_with_one_retry(user, config)
        if not resp.text:
            raise LLMRefusal("no text returned")
        return resp.text

    def _call_with_one_retry(self, user: str, config: types.GenerateContentConfig):
        try:
            return self._call(user, config)
        except errors.APIError as e:
            if e.code != 429:
                raise LLMError(str(e)) from e
        time.sleep(RATE_LIMIT_WAIT_SECONDS)   # free-tier rate limit: wait once, then retry once
        try:
            return self._call(user, config)
        except errors.APIError as e:
            raise LLMError(str(e)) from e

    def _call(self, user: str, config: types.GenerateContentConfig):
        return self.client.models.generate_content(model=self.model, contents=user, config=config)
