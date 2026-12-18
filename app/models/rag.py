from pydantic import BaseModel, Field

from app.models.llm import DEFAULT_MODEL, ClaudeModel


class RAGRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="A question about BEON.tech.")
    model: ClaudeModel = Field(default=DEFAULT_MODEL, description="Which Claude model answers.")
    top_k: int = Field(default=2, ge=1, le=10, description="How many documents to retrieve.")


class Source(BaseModel):
    id: str
    text: str
    score: float = Field(description="Relevance; higher is better. List: share of question words matched. Vector: cosine similarity.")


class RAGResponse(BaseModel):
    answer: str
    retriever: str = Field(description="'list' or 'vector'.")
    sources: list[Source] = Field(description="The documents the answer was based on.")
    model: str | None = Field(description="Model that answered; null when nothing relevant was found and no model was called.")
    input_tokens: int = 0
    output_tokens: int = 0
