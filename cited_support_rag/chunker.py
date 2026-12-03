"""Turn markdown docs into Chunks: one chunk per H2 section. Pure, no network."""

import hashlib
import re
from pathlib import Path

import frontmatter

from cited_support_rag.schemas import Chunk, DocMeta

ERROR_CODE_RE = re.compile(r"\bBXW-\d{3}\b")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def make_chunk_id(doc_id: str, section: str) -> str:
    # same input -> same id, so re-ingesting overwrites instead of duplicating
    raw = f"{doc_id}|{section}"
    return f"{doc_id}:{hashlib.sha1(raw.encode()).hexdigest()[:10]}"


def chunk_doc(path: Path) -> list[Chunk]:
    post = frontmatter.load(path)
    meta = DocMeta(**post.metadata)

    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in post.content.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks = []
    for section, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        header = f"{meta.title} | {section} | version {meta.api_version} | effective {meta.effective_date}"
        text = f"{header}\n\n{body}"
        chunks.append(Chunk(
            chunk_id=make_chunk_id(meta.doc_id, section),
            doc_id=meta.doc_id,
            doc_title=meta.title,
            doc_type=meta.doc_type,
            api_version=meta.api_version,
            release=meta.release,
            effective_date=meta.effective_date,
            section=section,
            topic=slugify(section),
            chunk_index=len(chunks),
            text=text,
            body=body,
            error_codes=sorted(set(ERROR_CODE_RE.findall(text))),
        ))
    return chunks


def chunk_docs(folder: Path) -> list[Chunk]:
    return [c for p in sorted(folder.glob("*.md")) for c in chunk_doc(p)]
