"""FastAPI app: POST /ask, GET /health, and the error contract."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from google import genai
from weaviate.exceptions import WeaviateBaseError

from cited_support_rag.config import Settings
from cited_support_rag.db import connect
from cited_support_rag.llm import GeminiLLM, LLMClient, LLMError
from cited_support_rag.pipeline import Retriever, answer_question
from cited_support_rag.retrieval import RetrievalError, WeaviateRetriever
from cited_support_rag.schemas import AskRequest, AskResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build every collaborator once at startup and hand them out via app.state."""
    s = Settings()
    try:
        client = connect(s)
    except WeaviateBaseError as e:
        raise RuntimeError(f"Weaviate not reachable at {s.weaviate_host}:{s.weaviate_http_port}. "
                           "Did you run `docker compose up -d`?") from e
    app.state.settings = s
    app.state.retriever = WeaviateRetriever(client.collections.get(s.collection), s.top_k, s.hybrid_alpha)
    app.state.llm = GeminiLLM(genai.Client(api_key=s.gemini_api_key), s.llm_model)
    yield
    client.close()


app = FastAPI(title="cited-support-rag", lifespan=lifespan)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_retriever(request: Request) -> WeaviateRetriever:
    return request.app.state.retriever


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask(req: AskRequest,
        retriever: Retriever = Depends(get_retriever),
        llm: LLMClient = Depends(get_llm),
        s: Settings = Depends(get_settings)) -> AskResponse:
    return answer_question(req, retriever, llm, s)


@app.get("/health")
def health(retriever: WeaviateRetriever = Depends(get_retriever)):
    chunks = retriever.count()
    if chunks == 0:
        return JSONResponse(status_code=503, content={
            "error": "index_empty", "detail": "Run python -m scripts.ingest"})
    return {"status": "ok", "chunks": chunks}


# Abstentions are 200s ("I don't know" is a correct answer). Only infrastructure fails with 5xx.
@app.exception_handler(RetrievalError)
async def retrieval_error(_: Request, exc: RetrievalError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": "retrieval_unavailable", "detail": str(exc)})


@app.exception_handler(LLMError)
async def llm_error(_: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"error": "llm_unavailable", "detail": str(exc)})
