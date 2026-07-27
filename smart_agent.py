"""
Smart Agent: Auto-Routing RAG + Web/LLM Assistant  (single-file version)
==========================================================================

One FastAPI app, one file. No dropdown / mode flag anywhere in the API --
every question hitting POST /chat is automatically routed to:

    - "rag"      -> answered from your uploaded PDFs via ChromaDB
    - "web"      -> answered using live web search (Tavily) for fresh info
    - "general"  -> answered directly by the base LLM (Gemini or DeepSeek)

ROUTING LOGIC (the core of the "AI decides, not a dropdown" requirement):
  1. Heuristic pre-check: no PDFs ingested yet -> "rag" is impossible.
     Freshness keywords ("today", "latest", "current", this year, etc.)
     bias toward "web".
  2. LLM classifier constrained to a strict Pydantic schema (RouteDecision)
     picks between rag / web / general for the ambiguous middle ground.
  3. Self-correction: if route == "rag" but the actual Chroma similarity
     score comes back below RAG_SIMILARITY_THRESHOLD, the graph falls back
     to "general" automatically instead of answering from irrelevant chunks.

Built with LangGraph so this is an actual agent graph:

    START -> route_node -> (conditional) -> rag_node | web_node | general_node -> END

--------------------------------------------------------------------------
SETUP
--------------------------------------------------------------------------
    pip install fastapi "uvicorn[standard]" langgraph langchain \
                langchain-community langchain-google-genai langchain-chroma \
                chromadb pydantic pydantic-settings python-dotenv pypdf \
                pdfplumber tavily-python python-multipart google-generativeai \
                requests langchain-text-splitters langchain-core

    export GEMINI_API_KEY=your_key_here
    export TAVILY_API_KEY=your_key_here     # optional, for web search
    # or put these in a .env file next to this script

    uvicorn smart_agent:app --reload --port 8000

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
    curl -X POST http://localhost:8000/upload-pdf -F "file=@mydoc.pdf"

    curl -X POST http://localhost:8000/chat \
      -H "Content-Type: application/json" \
      -d '{"message": "What does section 3 of mydoc say about liability?"}'

    curl -X POST http://localhost:8000/chat \
      -H "Content-Type: application/json" \
      -d '{"message": "What is the latest stable version of React?"}'

    curl -X POST http://localhost:8000/chat \
      -H "Content-Type: application/json" \
      -d '{"message": "Explain the difference between a list and a tuple"}'

Every /chat response includes "route_used" and "route_reason" so you can see
exactly why the agent picked that path.
"""

import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional, Type, TypedDict, TypeVar

import requests
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, File, HTTPException, UploadFile
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
 # pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field
try:
     # pyrefly: ignore [missing-import]
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:
    # pyrefly: ignore [missing-import]
    from pydantic import BaseSetting
    SettingsConfigDict = None

# pyrefly: ignore [missing-import]                      
from langgraph.graph import END, START, StateGraph


# ==========================================================================
# 1. CONFIG
# ==========================================================================

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    LLM_PROVIDER: str = "gemini"  # "gemini" or "deepseek"

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"

    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_MODEL: str = "deepseek-chat"

    TAVILY_API_KEY: str = ""

    CHROMA_PERSIST_DIR: str = "./data/chroma"
    PDF_STORAGE_DIR: str = "./data/pdfs"

    RAG_SIMILARITY_THRESHOLD: float = 0.35
    RAG_TOP_K: int = 4
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 150


settings = Settings()
os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
os.makedirs(settings.PDF_STORAGE_DIR, exist_ok=True)


# ==========================================================================
# 2. SCHEMAS (Pydantic structured output + API contracts)
# ==========================================================================

class RouteDecision(BaseModel):
    """Strict structured output the classifier LLM must return."""

    route: Literal["rag", "web", "general"] = Field(
        description=(
            "'rag' if the question is about the content of the user's uploaded "
            "PDF documents. 'web' if it needs current/real-time/recent information "
            "the model can't know from training. 'general' if it's a normal "
            "knowledge/reasoning/coding question answerable directly."
        )
    )
    reason: str = Field(description="One short sentence explaining the choice.")
    confidence: float = Field(ge=0.0, le=1.0, description="0-1 confidence in this route.")


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    route_used: Literal["rag", "web", "general"]
    route_reason: str
    sources: Optional[list[str]] = None


class UploadPdfResponse(BaseModel):
    filename: str
    chunks_indexed: int
    status: str


# ==========================================================================
# 3. LLM WRAPPER (Gemini / DeepSeek, plain + structured output)
# ==========================================================================

T = TypeVar("T", bound=BaseModel)


def _call_gemini(prompt: str, system: str | None = None) -> str:
     # pyrefly: ignore [missing-import]
    import google.generativeai as genai

    genai.configure(api_key=settings.GEMINI_API_KEY)
    model = genai.GenerativeModel(settings.GEMINI_MODEL, system_instruction=system)
    resp = model.generate_content(prompt)
    return resp.text


def _call_deepseek(prompt: str, system: str | None = None) -> str:
    url = "https://api.deepseek.com/chat/completions"
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}"},
        json={"model": settings.DEEPSEEK_MODEL, "messages": messages, "temperature": 0.3},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def call_llm(prompt: str, system: str | None = None) -> str:
    """Plain text completion using whichever provider is configured."""
    if settings.LLM_PROVIDER == "gemini":
        return _call_gemini(prompt, system)
    elif settings.LLM_PROVIDER == "deepseek":
        return _call_deepseek(prompt, system)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.LLM_PROVIDER}")


def call_llm_structured(prompt: str, schema: Type[T], system: str | None = None) -> T:
    """
    Force the LLM to return JSON matching `schema`, then parse + validate it
    with Pydantic. This is what makes the router deterministic instead of a
    fragile string match on the model's free-text reply.
    """
    schema_json = schema.model_json_schema()
    structured_system = (
        (system or "")
        + "\n\nYou MUST respond with ONLY valid JSON matching this exact schema, "
        + "no markdown fences, no preamble, no explanation outside the JSON:\n"
        + json.dumps(schema_json)
    )

    raw = call_llm(prompt, system=structured_system)

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    data = json.loads(cleaned)
    return schema.model_validate(data)


# ==========================================================================
# 4. RAG (PDF ingestion + Chroma retrieval + grounded answer)
# ==========================================================================

@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float  # similarity score, higher = more relevant (0-1 after normalization)


_vectorstore = None


def _get_vectorstore():
    """Lazily build the Chroma vector store (avoids requiring a valid API key at import time)."""
    global _vectorstore
    if _vectorstore is None:
        # pyrefly: ignore [missing-import]
        from langchain_chroma import Chroma
        # pyrefly: ignore [missing-import]
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=settings.GEMINI_API_KEY,
        )
        _vectorstore = Chroma(
            collection_name="smart_agent_pdfs",
            embedding_function=embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )
    return _vectorstore


def ingest_pdf(file_path: str, filename: str) -> int:
    """Extract text from a PDF, chunk it, embed it, store it in Chroma."""
    # pyrefly: ignore [missing-import]
    import pdfplumber
    # pyrefly: ignore [missing-import]
    from langchain_core.documents import Document
    # pyrefly: ignore [missing-import]
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(f"[Page {i + 1}]\n{page_text}")

    full_text = "\n\n".join(text_parts)
    if not full_text.strip():
        raise ValueError("No extractable text found in PDF (may be scanned/image-only).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(full_text)

    docs = [
        Document(page_content=chunk, metadata={"source": filename, "chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    _get_vectorstore().add_documents(docs)
    return len(docs)


def list_ingested_documents() -> list[str]:
    """Distinct filenames currently indexed -- used by the router as a cheap signal."""
    try:
        raw = _get_vectorstore().get(include=["metadatas"])
        sources = {m.get("source") for m in raw.get("metadatas", []) if m}
        return sorted(s for s in sources if s)
    except Exception:
        return []


def retrieve(question: str, k: int | None = None) -> list[RetrievedChunk]:
    """Similarity search against Chroma, returns chunks with normalized scores."""
    k = k or settings.RAG_TOP_K
    results = _get_vectorstore().similarity_search_with_relevance_scores(question, k=k)
    return [
        RetrievedChunk(text=doc.page_content, source=doc.metadata.get("source", "unknown"), score=score)
        for doc, score in results
    ]


def best_score(chunks: list[RetrievedChunk]) -> float:
    return max((c.score for c in chunks), default=0.0)


def generate_rag_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    context = "\n\n---\n\n".join(f"[Source: {c.source}]\n{c.text}" for c in chunks)
    system = (
        "You are a precise assistant that answers ONLY using the provided document "
        "excerpts. If the excerpts don't fully answer the question, say what's missing. "
        "Cite the source filename when relevant. Do not use outside knowledge."
    )
    prompt = f"Document excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    return call_llm(prompt, system=system)


# ==========================================================================
# 5. WEB SEARCH + GENERAL LLM ANSWER
# ==========================================================================

def web_search_answer(question: str) -> tuple[str, list[str]]:
    """Search the web via Tavily, then synthesize an answer with citations."""
    try:
          # pyrefly: ignore [missing-import]
        from tavily import TavilyClient
    except ImportError:
        return (
            "Web search isn't configured (tavily-python not installed). "
            "Answering from general knowledge instead:\n\n" + general_answer(question),
            [],
        )

    if not settings.TAVILY_API_KEY:
        return (
            "No TAVILY_API_KEY configured, so I can't fetch live results. "
            "Answering from general knowledge instead:\n\n" + general_answer(question),
            [],
        )

    client = TavilyClient(api_key=settings.TAVILY_API_KEY)
    results = client.search(question, max_results=5, include_answer=False)

    snippets, urls = [], []
    for r in results.get("results", []):
        snippets.append(f"- {r.get('title', '')}: {r.get('content', '')[:500]}")
        urls.append(r.get("url", ""))

    if not snippets:
        return general_answer(question), []

    context = "\n".join(snippets)
    system = (
        "You answer questions using the provided fresh web search snippets. "
        "Synthesize a clear, up-to-date answer. Mention if sources disagree. "
        "Do not fabricate details not present in the snippets."
    )
    prompt = f"Web search results:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    answer = call_llm(prompt, system=system)
    return answer, urls


def general_answer(question: str) -> str:
    """Plain LLM answer, no retrieval, no tools -- for ordinary knowledge/reasoning/coding Qs."""
    system = "You are a helpful, accurate assistant. Answer clearly and concisely."
    return call_llm(question, system=system)


# ==========================================================================
# 6. ROUTER (the "brain" that removes the need for a dropdown)
# ==========================================================================

FRESHNESS_PATTERNS = [
    r"\btoday\b", r"\byesterday\b", r"\bthis week\b", r"\bright now\b",
    r"\bcurrent(ly)?\b", r"\blatest\b", r"\bnewest\b", r"\bup[- ]?to[- ]?date\b",
    r"\bstock price\b", r"\bweather\b", r"\bnews\b", r"\bwho is the (current|new)\b",
    r"\bexchange rate\b", r"\bscore\b",
]


def _has_freshness_cue(question: str) -> bool:
    q = question.lower()
    if re.search("|".join(FRESHNESS_PATTERNS), q):
        return True
    year = datetime.now().year
    if str(year) in q or str(year + 1) in q:
        return True
    return False


def decide_route(question: str) -> RouteDecision:
    ingested_docs = list_ingested_documents()

    # --- Heuristic layer ---
    if not ingested_docs and _has_freshness_cue(question):
        return RouteDecision(
            route="web",
            reason="No PDFs ingested and the question needs current information.",
            confidence=0.9,
        )

    # --- LLM classifier layer ---
    doc_list_str = ", ".join(ingested_docs) if ingested_docs else "(none uploaded yet)"
    today = datetime.now().strftime("%Y-%m-%d")

    system = (
        "You are a routing classifier for an AI assistant. Decide which tool should "
        "answer the user's question. Choose exactly one route:\n"
        "- 'rag': the question is plausibly about the content of the user's uploaded "
        "PDF documents (asks about specifics, clauses, data, sections, names, numbers "
        "that would live inside a document).\n"
        "- 'web': the question needs current, real-time, or very recent information "
        "(news, prices, scores, 'latest version', current office-holders, etc.) that "
        "isn't in the PDFs and isn't reliably known from training data.\n"
        "- 'general': a normal knowledge, reasoning, coding, writing, or explanation "
        "question answerable directly without documents or live data.\n"
        "If there are no uploaded PDFs, 'rag' is never a valid choice."
    )
    prompt = (
        f"Today's date: {today}\n"
        f"Uploaded PDF filenames available for retrieval: {doc_list_str}\n\n"
        f"User question: {question}\n\n"
        "Return the RouteDecision JSON."
    )

    try:
        decision = call_llm_structured(prompt, RouteDecision, system=system)
    except Exception:
        return RouteDecision(
            route="general",
            reason="Router classifier failed; defaulting to general LLM answer.",
            confidence=0.3,
        )

    if decision.route == "rag" and not ingested_docs:
        decision.route = "web" if _has_freshness_cue(question) else "general"
        decision.reason += " (overridden: no PDFs are ingested)"

    return decision


# ==========================================================================
# 7. LANGGRAPH WIRING (router -> rag/web/general, with RAG self-correction)
# ==========================================================================

class AgentState(TypedDict, total=False):
    question: str
    route: Literal["rag", "web", "general"]
    route_reason: str
    answer: str
    sources: list[str]


def route_node(state: AgentState) -> AgentState:
    decision = decide_route(state["question"])
    return {"route": decision.route, "route_reason": decision.reason}


def rag_node(state: AgentState) -> AgentState:
    question = state["question"]
    chunks = retrieve(question)
    top_score = best_score(chunks)

    if not chunks or top_score < settings.RAG_SIMILARITY_THRESHOLD:
        # Retrieval quality too low -- self-correct instead of hallucinating.
        answer = general_answer(question)
        return {
            "answer": answer,
            "route": "general",
            "route_reason": (
                state.get("route_reason", "")
                + f" | Fallback: best PDF match score {top_score:.2f} was below "
                f"threshold {settings.RAG_SIMILARITY_THRESHOLD}, so answered from "
                "general knowledge instead of unreliable document matches."
            ),
            "sources": [],
        }

    answer = generate_rag_answer(question, chunks)
    sources = sorted({c.source for c in chunks})
    return {"answer": answer, "sources": sources}


def web_node(state: AgentState) -> AgentState:
    answer, urls = web_search_answer(state["question"])
    return {"answer": answer, "sources": urls}


def general_node(state: AgentState) -> AgentState:
    answer = general_answer(state["question"])
    return {"answer": answer, "sources": []}


def _route_selector(state: AgentState) -> str:
    return state["route"]


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route", route_node)
    graph.add_node("rag", rag_node)
    graph.add_node("web", web_node)
    graph.add_node("general", general_node)

    graph.set_entry_point("route")
    graph.add_conditional_edges(
        "route",
        _route_selector,
        {"rag": "rag", "web": "web", "general": "general"},
    )
    graph.add_edge("rag", END)
    graph.add_edge("web", END)
    graph.add_edge("general", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_agent(question: str) -> AgentState:
    graph = get_graph()
    return graph.invoke({"question": question})


# ==========================================================================
# 8. FASTAPI APP
# ==========================================================================

app = FastAPI(title="Smart Agent: Auto-Routing RAG + Web/LLM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {
        "status": "ok",
        "llm_provider": settings.LLM_PROVIDER,
        "ingested_pdfs": list_ingested_documents(),
    }


@app.post("/upload-pdf", response_model=UploadPdfResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    dest_path = os.path.join(settings.PDF_STORAGE_DIR, safe_name)

    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        num_chunks = ingest_pdf(dest_path, filename=file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    return UploadPdfResponse(filename=file.filename, chunks_indexed=num_chunks, status="indexed")


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    The single entrypoint. No mode/route parameter -- the agent graph
    decides internally whether this needs PDF retrieval, a web search,
    or a plain LLM answer.
    """
    if not req.message.strip():
        raise HTTPException(400, "message must not be empty.")

    result = run_agent(req.message)

    return ChatResponse(
        answer=result["answer"],
        route_used=result["route"],
        route_reason=result.get("route_reason", ""),
        sources=result.get("sources", []),
    )


if __name__ == "__main__":
    # pyrefly: ignore [missing-import]
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
