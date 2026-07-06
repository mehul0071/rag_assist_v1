from pydantic import BaseModel, Field
from typing import List, Optional


class Source(BaseModel):
    source: str
    page: Optional[int] = None


class QueryRequest(BaseModel):
    question: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What is supervised learning?"
            }
        }
    }


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source] = []

    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": "RAG stands for Retrieval Augmented Generation...",
                "sources": [
                    {"source": "knowledge_base/notes/rag.md", "page": None}
                ]
            }
        }
    }


class DocumentMetadata(BaseModel):
    title: str = Field(..., description="Clear, concise title")
    summary: str = Field(..., description="One or two sentence summary")
    document_type: str = Field(..., description="e.g., Research_Paper, Report, Meeting_Notes, Code_Doc, Article, Legal, HR, Invoice, Other")
    tags: List[str] = Field(default_factory=list, description="Broad, useful tags")
    entities: List[str] = Field(default_factory=list, description="Key people, companies, technologies")
    domain: str = Field(..., description="Broad domain like AI, Business, Legal, Science, Finance")
    language: str = "en"
    importance: int = Field(1, ge=1, le=5, description="1-5 importance score")
    confidence: float = Field(..., ge=0.0, le=1.0, description="LLM confidence score")
    created_date: Optional[str] = None
    last_modified: Optional[str] = None
    extracted_at: str