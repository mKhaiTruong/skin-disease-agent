from pathlib import Path
from dataclasses import dataclass
from typing import Annotated, TypedDict, Optional
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

@dataclass(frozen=True)
class PostgresConfig:
    host:   str
    port:   str
    user:   str
    password: str
    dbname: str

@dataclass(frozen=True)
class VisionConfig:
    api_url: str
    conf_threshold: int

def use_latest(old, new):
    return new if new != b"" else old

class AgentState(TypedDict):
    image_path:     Optional[str] 
    image_bytes:    Annotated[Optional[bytes], use_latest]
    disease:        Optional[str]
    confidence:     Optional[float]
    needs_review:   Optional[bool]
    log_id:         Optional[int]
    rag_context:    Optional[str]
    recommendation: Optional[dict]
    
    messages:       Annotated[list, add_messages]
    is_followup:    bool
    reply:          Optional[str]
    
@dataclass(frozen=True)
class RagConfig:
    pdf_path:           Path
    chroma_dir:         Path
    embedding_model:    str
    chunk_size:         int
    chunk_overlap:      int
    top_k:              int

class RecommendationSchema(BaseModel):
    recommendations: Annotated[
        list[str],
        Field(description="3-5 actionable recommendations for the patient", min_length=3, max_length=5)
    ]
    next_steps: Annotated[
        list[str],
        Field(description="3-5 concrete next steps to take", min_length=3, max_length=5)
    ]
    tips: Annotated[
        list[str],
        Field(description="3-5 general care tips", min_length=3, max_length=5)
    ]