from pydantic import BaseModel, Field

# Owner ids are derived from the authenticated user (see app.auth.Principal.id).
OWNER_ID_PATTERN = r"^u_[0-9a-f]{32}$"


class UploadResponse(BaseModel):
    filename: str
    pages: int
    chunks: int
    time_taken: float


class ChatRequest(BaseModel):
    question: str = Field(..., max_length=4096)


class Citation(BaseModel):
    chunk_id: str
    filename: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]


class HealthResponse(BaseModel):
    status: str = "ok"
    model_ready: bool = False
    embed_model: str


class DocumentsResponse(BaseModel):
    """The caller's own indexed documents."""

    chunks_indexed: int
    docs_ingested: list[str]


class MeResponse(BaseModel):
    id: str
    subject: str
    issuer: str
    name: str
    roles: list[str]
    tenant_id: str


class OwnerSummary(BaseModel):
    owner_id: str
    label: str
    documents: list[str]
    chunks: int


class StatusResponse(BaseModel):
    status: str = "ok"
    message: str = ""


class ErrorResponse(BaseModel):
    detail: str
