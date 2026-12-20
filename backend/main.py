import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import history_db
from rag_pipeline import EmbeddingRateLimitError, RAGPipeline

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploaded_pdfs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

history_db.initialize_database()

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,128}$")

app = FastAPI(title="DocuMind RAG Chat API")

# Allow the React frontend (desktop & mobile) to connect with custom X-User-Id header.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
)

_rag_pipeline = None
_rag_lock = threading.Lock()


def get_rag_pipeline() -> RAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        with _rag_lock:
            if _rag_pipeline is None:
                _rag_pipeline = RAGPipeline()
    return _rag_pipeline


def get_user_id(x_user_id: str | None = Header(default=None, alias="X-User-Id")) -> str:
    if not x_user_id:
        raise HTTPException(
            status_code=400,
            detail="Missing X-User-Id header. Please refresh the page.",
        )

    cleaned = x_user_id.strip()
    if not USER_ID_PATTERN.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-User-Id header.",
        )

    return cleaned


class ChatRequest(BaseModel):
    question: str
    pdf_id: str


def _ensure_pdf_indexed(pipeline: RAGPipeline, record: dict, user_id: str):
    """Ensure chunks exist in ChromaDB for this user's PDF; re-index only if missing."""
    if pipeline.has_pdf_chunks(record["id"], user_id):
        return record["pages"], record["chunks"]

    stored_path = record["stored_path"]
    if not os.path.exists(stored_path):
        raise HTTPException(
            status_code=404,
            detail="The saved PDF file could not be found.",
        )

    result = pipeline.load_pdf(
        stored_path,
        record["filename"],
        user_id=user_id,
        pdf_id=record["id"],
    )
    history_db.update_pdf_stats(
        record["id"],
        user_id,
        result["pages"],
        result["chunks"],
    )
    return result["pages"], result["chunks"]


@app.get("/")
def home():
    return {"message": "DocuMind API is running!"}


@app.get("/api/health")
def health_check():
    return {"status": "healthy"}


@app.get("/api/history")
def get_pdf_history(user_id: str = Depends(get_user_id)):
    try:
        return {
            "history": history_db.list_pdfs(user_id),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve PDF history: {str(exc)}",
        )


@app.delete("/api/history/{pdf_id}")
def delete_pdf_from_history(pdf_id: str, user_id: str = Depends(get_user_id)):
    record = history_db.get_pdf(pdf_id, user_id)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="PDF not found in your history.",
        )

    stored_path = Path(record["stored_path"])

    try:
        deleted = history_db.delete_pdf(pdf_id, user_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="PDF history record could not be deleted.",
            )

        if stored_path.exists():
            stored_path.unlink()

        if _rag_pipeline is not None:
            _rag_pipeline.delete_pdf_chunks(pdf_id, user_id)
        else:
            # Clean up ChromaDB chunks even if the pipeline was not initialized yet.
            try:
                get_rag_pipeline().delete_pdf_chunks(pdf_id, user_id)
            except Exception:
                pass

        return {
            "message": "PDF deleted successfully.",
            "id": pdf_id,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete PDF: {str(exc)}",
        )


@app.post("/api/history/{pdf_id}/activate")
def activate_pdf(pdf_id: str, user_id: str = Depends(get_user_id)):
    record = history_db.get_pdf(pdf_id, user_id)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="PDF not found in your history.",
        )

    try:
        pipeline = get_rag_pipeline()
        pages, chunks = _ensure_pdf_indexed(pipeline, record, user_id)
        messages = history_db.list_chat_messages(user_id, pdf_id)

        return {
            "message": "PDF activated successfully.",
            "id": pdf_id,
            "filename": record["filename"],
            "pages": pages,
            "chunks": chunks,
            "messages": messages,
        }
    except HTTPException:
        raise
    except EmbeddingRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not activate PDF: {str(exc)}",
        )


@app.get("/api/history/{pdf_id}/chats")
def get_pdf_chats(pdf_id: str, user_id: str = Depends(get_user_id)):
    record = history_db.get_pdf(pdf_id, user_id)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="PDF not found in your history.",
        )

    try:
        return {
            "pdf_id": pdf_id,
            "messages": history_db.list_chat_messages(user_id, pdf_id),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve chat history: {str(exc)}",
        )


@app.delete("/api/history/{pdf_id}/chats")
def clear_pdf_chats(pdf_id: str, user_id: str = Depends(get_user_id)):
    record = history_db.get_pdf(pdf_id, user_id)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="PDF not found in your history.",
        )

    try:
        deleted_count = history_db.clear_chat_messages(user_id, pdf_id)
        return {
            "message": "Chat history cleared.",
            "pdf_id": pdf_id,
            "deleted": deleted_count,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not clear chat history: {str(exc)}",
        )


@app.post("/api/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    user_id: str = Depends(get_user_id),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid PDF file.",
        )

    pdf_id = str(uuid.uuid4())
    stored_path = UPLOAD_DIR / f"{pdf_id}.pdf"

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        stored_path.write_bytes(contents)

        # Run CPU/network-heavy indexing in a worker thread so concurrent chats stay fast.
        def _index():
            pipeline = get_rag_pipeline()
            return pipeline.load_pdf(
                str(stored_path),
                file.filename,
                user_id=user_id,
                pdf_id=pdf_id,
            )

        result = await run_in_threadpool(_index)

        record = {
            "id": pdf_id,
            "user_id": user_id,
            "filename": file.filename,
            "stored_path": str(stored_path),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "pages": result["pages"],
            "chunks": result["chunks"],
        }
        history_db.add_pdf(record)

        return {
            "message": "PDF processed successfully.",
            "id": pdf_id,
            "filename": file.filename,
            "uploaded_at": record["uploaded_at"],
            "pages": result["pages"],
            "chunks": result["chunks"],
        }
    except HTTPException:
        if stored_path.exists():
            stored_path.unlink()
        raise
    except EmbeddingRateLimitError as exc:
        if stored_path.exists():
            stored_path.unlink()
        raise HTTPException(
            status_code=429,
            detail=str(exc),
        )
    except ValueError as exc:
        if stored_path.exists():
            stored_path.unlink()
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )
    except Exception as exc:
        if stored_path.exists():
            stored_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Could not process PDF: {str(exc)}",
        )
    finally:
        await file.close()


def _prepare_chat(request: ChatRequest, user_id: str):
    pdf_id = request.pdf_id.strip()
    question = request.question.strip()

    if not pdf_id:
        raise HTTPException(
            status_code=400,
            detail="Please select or upload a PDF before asking a question.",
        )

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question.",
        )

    record = history_db.get_pdf(pdf_id, user_id)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="PDF not found in your history.",
        )

    pipeline = get_rag_pipeline()
    recent_history = history_db.get_recent_chat_messages(user_id, pdf_id, limit=6)

    # Hot path: query ChromaDB directly without an extra pre-check round-trip.
    try:
        sources, messages = pipeline.prepare_answer(
            question=question,
            pdf_id=pdf_id,
            user_id=user_id,
            chunk_count=record["chunks"],
            chat_history=recent_history,
        )
    except ValueError as exc:
        if "No indexed chunks found" not in str(exc):
            raise
        # Self-heal if chunks are missing (e.g., server disk reset or legacy PDF).
        _, chunk_count = _ensure_pdf_indexed(pipeline, record, user_id)
        sources, messages = pipeline.prepare_answer(
            question=question,
            pdf_id=pdf_id,
            user_id=user_id,
            chunk_count=chunk_count,
            chat_history=recent_history,
        )

    return pipeline, pdf_id, question, sources, messages


@app.post("/api/chat")
def chat(request: ChatRequest, user_id: str = Depends(get_user_id)):
    try:
        pipeline, pdf_id, question, sources, messages = _prepare_chat(request, user_id)
        answer_text = pipeline.generate_answer(messages)

        history_db.add_chat_message(user_id, pdf_id, "user", question)
        history_db.add_chat_message(user_id, pdf_id, "assistant", answer_text, sources=sources)

        return {
            "answer": answer_text,
            "sources": sources,
        }
    except HTTPException:
        raise
    except EmbeddingRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not generate an answer: {str(exc)}",
        )


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest, user_id: str = Depends(get_user_id)):
    try:
        pipeline, pdf_id, question, sources, messages = _prepare_chat(request, user_id)
    except HTTPException:
        raise
    except EmbeddingRateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not prepare answer: {str(exc)}",
        )

    # Save user question immediately before streaming the assistant reply.
    history_db.add_chat_message(user_id, pdf_id, "user", question)

    def event_generator():
        yield json.dumps({"type": "sources", "sources": sources}) + "\n"
        answer_parts = []
        try:
            for token in pipeline.stream_tokens(messages):
                answer_parts.append(token)
                yield json.dumps({"type": "token", "token": token}) + "\n"

            full_answer = "".join(answer_parts)
            history_db.add_chat_message(
                user_id,
                pdf_id,
                "assistant",
                full_answer,
                sources=sources,
            )
            yield json.dumps({"type": "done", "answer": full_answer}) + "\n"
        except Exception as exc:
            yield json.dumps({
                "type": "error",
                "detail": f"Could not finish generating the answer: {str(exc)}",
            }) + "\n"

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
