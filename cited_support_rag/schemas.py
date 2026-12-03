"""All Pydantic models: doc metadata, chunks, the /ask API and the LLM's JSON answer."""

from datetime import date
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocType(str, Enum):
    api_reference = "api_reference"
    release_notes = "release_notes"
    troubleshooting = "troubleshooting"

ApiVersion = Literal["v1", "v2", "all"]

class AbstainReason(str, Enum):
    low_relevance = "low_relevance"                  # nothing in the docs is close enough
    unknown_error_code = "unknown_error_code"        # question names a code the docs never mention
    version_conflict = "version_conflict"            # versions disagree and the version is unclear
    not_in_sources = "not_in_sources"                # LLM read the sources and said they don't answer it
    citation_check_failed = "citation_check_failed"  # LLM answered but citations didn't validate
    llm_refused = "llm_refused"                      # provider declined the request


class DocMeta(BaseModel):
    """Front-matter of one markdown file. Validated at ingest, so a typo fails loudly."""
    model_config = ConfigDict(extra='forbid')

    doc_id: str = Field(pattern=r"^[a-z0-9][a-z0-9.\-]*$")
    title: str
    doc_type: DocType
    api_version: ApiVersion
    release: str | None = None
    effective_date: date

class Chunk(BaseModel):
    """One H2 section of one doc. Exactly what gets stored in Weaviate."""
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: DocType
    api_version: ApiVersion
    release: str | None = None
    effective_date: date
    section: str
    topic: str                    # slug of the H2, e.g. "rate-limits" (conflict grouping)
    chunk_index: int
    text: str                     # contextual header + body (what gets embedded)
    body: str                     # body only (what the LLM sees)
    error_codes: list[str] = []


class AskRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="The user's support question.",
    )
    api_version: Literal["v1", "v2"] | None = Field(
        default=None,
        description="Optional explicit version. Overrides detection from the question text.",
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


class Citation(BaseModel):
    doc: str = Field(description="doc_id, e.g. 'api-reference'.")
    section: str = Field(description="Section heading, e.g. 'Rate limits'.")
    version: ApiVersion
    effective_date: date
    chunk_id: str


class RetrievedChunk(BaseModel):
    """A chunk plus the hybrid score retrieval gave it."""
    chunk: Chunk
    score: float | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    abstained: bool
    abstain_reason: AbstainReason | None = Field(
        default=None,
        description="Why the bot declined to answer. Null when it answered.",
    )
    version_used: str = Field(description="'v1', 'v2', or 'v1+v2' for a conflict explanation.")


class LLMAnswer(BaseModel):
    """The JSON object the LLM must return. Our code builds AskResponse from it."""
    model_config = ConfigDict(extra='forbid')

    answerable: bool              # false: the sources don't answer the question
    conflict: bool                # true: sources disagree in a way that matters
    answer: str                   # prose with inline [S1]-style markers
    cited_sources: list[str]
