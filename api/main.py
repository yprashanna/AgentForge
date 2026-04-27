"""
FastAPI backend for AgentForge.
Handles document uploads, task submission, status polling, and approval actions.
Deploy on Render's free tier — works great for demo/prod use.
"""

import asyncio
import os
import uuid
import tempfile
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# local imports
from core.message_bus import MessageBus, Message, MessageType
from core.memory import SharedMemory
from core.orchestrator import Orchestrator
from agents import PlannerAgent, ResearcherAgent, CoderAgent, CriticAgent, ExecutorAgent
from rag.document_loader import DocumentLoader
from rag.embeddings import EmbeddingModel
from rag.retriever import FAISSRetriever


# ---- app state (shared across requests) ----

class AppState:
    """Holds shared objects that survive across requests."""
    bus: MessageBus = None
    memory: SharedMemory = None
    orchestrator: Orchestrator = None
    retriever: FAISSRetriever = None
    doc_loader: DocumentLoader = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize everything on startup, clean up on shutdown."""
    logger.info("Initializing AgentForge...")

    state.bus = MessageBus()
    state.memory = SharedMemory()
    state.doc_loader = DocumentLoader()

    # set up RAG components
    embedder = EmbeddingModel()
    state.retriever = FAISSRetriever(embedding_model=embedder)

    # set up orchestrator
    state.orchestrator = Orchestrator(message_bus=state.bus, memory=state.memory)

    # register agents
    state.orchestrator.register_agent("planner", PlannerAgent(state.bus, state.memory))
    state.orchestrator.register_agent(
        "researcher", ResearcherAgent(state.bus, state.memory, retriever=state.retriever)
    )
    state.orchestrator.register_agent("coder", CoderAgent(state.bus, state.memory))
    state.orchestrator.register_agent("critic", CriticAgent(state.bus, state.memory))
    state.orchestrator.register_agent("executor", ExecutorAgent(state.bus, state.memory))

    logger.info("AgentForge ready ✓")
    yield

    # cleanup on shutdown (nothing major here)
    logger.info("Shutting down AgentForge")


# ---- create the app ----

app = FastAPI(
    title="AgentForge API",
    description=(
        "Multi-agent AI orchestration framework. "
        "100% free — powered by Groq/Gemini free tiers and local embeddings."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- request/response models ----

class TaskRequest(BaseModel):
    query: str = Field(..., description="The task or question for the agents to solve", min_length=5)
    human_in_loop: bool = Field(
        default=True,
        description="Whether to require human approval before final output",
    )
    task_id: Optional[str] = Field(default=None, description="Custom task ID (auto-generated if not provided)")


class TaskResponse(BaseModel):
    task_id: str
    status: str
    message: str


class ApprovalRequest(BaseModel):
    approved: bool = Field(..., description="True to approve, False to reject")


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    query: str
    subtasks: list
    results: dict
    critic_feedback: str
    final_output: str
    approved: bool
    message_count: int


# ---- background task runner ----

async def _run_task_bg(task_id: str, query: str, human_in_loop: bool):
    """Runs the orchestrator in the background. Errors are caught and stored in memory."""
    try:
        await state.orchestrator.run(query=query, task_id=task_id, human_in_loop=human_in_loop)
    except Exception as e:
        logger.error(f"Background task {task_id} failed: {e}")
        try:
            state.memory.update_task_context(task_id, status="failed")
        except Exception:
            pass


# ---- routes ----

@app.get("/", tags=["health"])
async def root():
    """Health check / welcome."""
    return {
        "name": "AgentForge",
        "status": "running",
        "version": "1.0.0",
        "llm_provider": os.getenv("LLM_PROVIDER", "groq"),
        "docs": "/docs",
    }


@app.get("/health", tags=["health"])
async def health():
    return {"status": "healthy", "indexed_docs": state.retriever.document_count if state.retriever else 0}


@app.post("/tasks", response_model=TaskResponse, tags=["tasks"])
async def submit_task(request: TaskRequest, background_tasks: BackgroundTasks):
    """
    Submit a new task to the agent pipeline.
    The task runs asynchronously — poll /tasks/{task_id} for status.
    """
    task_id = request.task_id or str(uuid.uuid4())[:8]

    # check for duplicate
    if state.memory.get_task_context(task_id):
        raise HTTPException(status_code=409, detail=f"Task {task_id} already exists")

    # create context immediately so status polling works right away
    state.memory.create_task_context(task_id, request.query)

    # run in background — don't block the HTTP response
    background_tasks.add_task(
        _run_task_bg, task_id, request.query, request.human_in_loop
    )

    logger.info(f"Task {task_id} submitted: {request.query[:60]}...")
    return TaskResponse(
        task_id=task_id,
        status="submitted",
        message=f"Task submitted. Poll GET /tasks/{task_id} for status.",
    )


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse, tags=["tasks"])
async def get_task_status(task_id: str):
    """Get the current status and results of a task."""
    ctx = state.memory.get_task_context(task_id)
    if not ctx:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    return TaskStatusResponse(
        task_id=ctx.task_id,
        status=ctx.status,
        query=ctx.original_query,
        subtasks=ctx.subtasks,
        results=ctx.results,
        critic_feedback=ctx.critic_feedback,
        final_output=ctx.final_output,
        approved=ctx.approved,
        message_count=state.bus.message_count,
    )


@app.get("/tasks", tags=["tasks"])
async def list_tasks():
    """List all tasks (paginated in a real app, but fine for demo)."""
    return {"tasks": state.memory.get_all_tasks()}


@app.post("/tasks/{task_id}/approve", tags=["tasks"])
async def approve_task(task_id: str, request: ApprovalRequest):
    """
    Human-in-the-loop approval gate.
    Call this with {"approved": true} to proceed, {"approved": false} to reject.
    """
    ctx = state.memory.get_task_context(task_id)
    if not ctx:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    if ctx.status not in ("awaiting_approval", "running"):
        raise HTTPException(
            status_code=400,
            detail=f"Task {task_id} is not awaiting approval (status: {ctx.status})",
        )

    if request.approved:
        await state.orchestrator.approve_task(task_id)
        return {"message": "Task approved — final output will be generated"}
    else:
        await state.orchestrator.reject_task(task_id)
        return {"message": "Task rejected"}


@app.delete("/tasks/{task_id}", tags=["tasks"])
async def delete_task(task_id: str):
    """Remove a task from memory."""
    ctx = state.memory.get_task_context(task_id)
    if not ctx:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")

    state.memory.clear_task(task_id)
    return {"message": f"Task {task_id} deleted"}


@app.post("/documents/upload", tags=["documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document (PDF, DOCX, TXT, MD) to the knowledge base.
    Chunks and embeds it automatically.
    """
    allowed_extensions = {".pdf", ".docx", ".txt", ".md"}
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {allowed_extensions}",
        )

    # save to a temp file — we need a path for the loaders
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=file_ext, prefix="agentforge_upload_"
    ) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        chunks = state.doc_loader.load(tmp_path, source_name=file.filename)
        added = state.retriever.add_documents(chunks)

        return {
            "filename": file.filename,
            "chunks_added": added,
            "total_indexed": state.retriever.document_count,
            "message": f"Successfully indexed '{file.filename}' ({added} chunks)",
        }
    except Exception as e:
        logger.error(f"Upload failed for {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        os.unlink(tmp_path)


@app.get("/documents", tags=["documents"])
async def list_documents():
    """List all indexed document sources."""
    return {
        "sources": state.retriever.sources if state.retriever else [],
        "total_chunks": state.retriever.document_count if state.retriever else 0,
    }


@app.delete("/documents/{source_name}", tags=["documents"])
async def delete_document(source_name: str):
    """Remove a document from the index by source name."""
    removed = state.retriever.delete_source(source_name)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Source '{source_name}' not found")
    return {"message": f"Removed {removed} chunks from '{source_name}'"}


@app.delete("/documents", tags=["documents"])
async def clear_documents():
    """Wipe the entire document index."""
    state.retriever.clear()
    return {"message": "Document index cleared"}


@app.get("/tasks/{task_id}/messages", tags=["tasks"])
async def get_task_messages(task_id: str):
    """Get all bus messages for a task — useful for debugging."""
    messages = [
        m.to_dict()
        for m in state.bus.get_history()
        if m.metadata.get("task_id") == task_id
    ]
    return {"task_id": task_id, "messages": messages}
