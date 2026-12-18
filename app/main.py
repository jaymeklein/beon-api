from fastapi import FastAPI, HTTPException

from app.models import AskRequest, LLMResponse, RAGRequest, RAGResponse
from app.rag.retrievers import Retriever, get_list_retriever, get_vector_retriever
from app.rag.service import answer_question
from app.services.llm import LLMError, ask_llm

app = FastAPI(title="Beon API")


@app.post("/llm/ask", response_model=LLMResponse)
def ask(request: AskRequest) -> LLMResponse:
    try:
        return ask_llm(request.prompt, system=request.system, model=request.model)
    except LLMError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e


def _answer(request: RAGRequest, retriever: Retriever) -> RAGResponse:
    try:
        return answer_question(request.question, retriever, model=request.model, top_k=request.top_k)
    except LLMError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from e


@app.post("/rag/list/ask", response_model=RAGResponse, tags=["rag"])
def rag_list_ask(request: RAGRequest) -> RAGResponse:
    """Example 1: answer about BEON.tech, retrieving by keyword match over a plain list."""
    return _answer(request, get_list_retriever())


@app.post("/rag/vector/ask", response_model=RAGResponse, tags=["rag"])
def rag_vector_ask(request: RAGRequest) -> RAGResponse:
    """Example 2: answer about BEON.tech, retrieving by semantic search in a Chroma vector DB."""
    try:
        retriever = get_vector_retriever()
    except ImportError as e:
        raise HTTPException(status_code=503, detail="chromadb is not installed; see README.") from e
    return _answer(request, retriever)
