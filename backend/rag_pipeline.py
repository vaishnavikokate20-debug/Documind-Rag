from collections import OrderedDict
import os
from pathlib import Path
import re
import threading
import time

import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)
VECTOR_STORE_PATH = BASE_DIR / "data" / "vector_store"
COLLECTION_NAME = "pdf_documents_gemini"

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "that", "the", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your", "about",
    "tell", "give", "please", "pdf", "document", "explain", "describe",
})

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
RETRY_DELAY_PATTERN = re.compile(
    r"(?:retry\s+in|retryDelay['\"]?\s*[:=]\s*['\"]?)\s*(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)


class EmbeddingRateLimitError(RuntimeError):
    """Raised when the embedding API exceeds its rate limit after retries."""


def _is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc).upper()
    return "429" in message or "RESOURCE_EXHAUSTED" in message or "RATE LIMIT" in message


def _extract_retry_delay(exc: Exception, default: float = 20.0) -> float:
    match = RETRY_DELAY_PATTERN.search(str(exc))
    if match:
        return min(float(match.group(1)) + 1.5, 65.0)
    return default


def _tokenize(text):
    return {
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    }


def _extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content) if content else ""


class RAGPipeline:

    def __init__(self):
        groq_api_key = os.getenv("GROQ_API_KEY")
        gemini_api_key = os.getenv("GEMINI_API_KEY")

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is missing.")

        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=gemini_api_key,
        )

        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        llm_kwargs = {
            "model": groq_model,
            "groq_api_key": groq_api_key,
            "temperature": 0,
            "max_retries": 2,
            "timeout": 45,
        }

        # Reduce hidden chain-of-thought latency on reasoning models
        # while keeping grounded RAG answers accurate.
        if "gpt-oss" in groq_model.lower():
            llm_kwargs["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")

        try:
            self.llm = ChatGroq(**llm_kwargs)
        except TypeError:
            llm_kwargs.pop("reasoning_effort", None)
            self.llm = ChatGroq(**llm_kwargs)

        # Larger chunks cut Gemini free-tier embedding requests roughly in half
        # while keeping lists, tables, and explanations intact for better answers.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1800,
            chunk_overlap=200,
        )

        VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=str(VECTOR_STORE_PATH)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._chroma_write_lock = threading.Lock()

        # Thread-safe LRU cache for query embeddings to avoid repeat API calls.
        self._query_cache = OrderedDict()
        self._query_cache_lock = threading.Lock()
        self._query_cache_max_size = 256

    def _embed_query_cached(self, question):
        cache_key = " ".join(question.lower().split())

        with self._query_cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return cached

        try:
            vector = self.embedding_model.embed_query(question)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                raise EmbeddingRateLimitError(
                    "The embedding service is temporarily rate-limited. "
                    "Please wait a few seconds and try again."
                ) from exc
            raise

        with self._query_cache_lock:
            self._query_cache[cache_key] = vector
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > self._query_cache_max_size:
                self._query_cache.popitem(last=False)

        return vector

    def has_pdf_chunks(self, pdf_id, user_id):
        result = self.collection.get(
            where={"$and": [{"pdf_id": pdf_id}, {"user_id": user_id}]},
            limit=1,
            include=[],
        )
        return len(result.get("ids") or []) > 0

    def _embed_documents_with_retry(self, chunks, batch_size=25, max_retries=2):
        vectors = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            attempt = 0
            while True:
                try:
                    vectors.extend(self.embedding_model.embed_documents(batch))
                    break
                except Exception as exc:
                    if not _is_rate_limit_error(exc):
                        raise
                    if attempt >= max_retries:
                        wait_hint = int(round(_extract_retry_delay(exc, default=60.0)))
                        raise EmbeddingRateLimitError(
                            "Gemini's free-tier embedding limit (100 chunks/minute) was reached. "
                            f"Please wait about {wait_hint} seconds and try uploading again."
                        ) from exc
                    delay = _extract_retry_delay(exc, default=25.0)
                    time.sleep(delay)
                    attempt += 1
        return vectors

    def load_pdf(self, file_path, filename, user_id, pdf_id=None):
        if not user_id:
            raise ValueError("user_id is required to index a PDF.")

        loader = PyPDFLoader(str(file_path))
        pages = loader.load()

        if not pages:
            raise ValueError("No readable pages found in this PDF.")

        documents = [
            doc
            for doc in self.text_splitter.split_documents(pages)
            if doc.page_content.strip()
        ]

        if not documents:
            raise ValueError(
                "No readable text found in this PDF. "
                "If it is a scanned/image-only PDF, please upload a text-based PDF."
            )

        resolved_pdf_id = pdf_id or Path(file_path).stem
        chunks = [doc.page_content for doc in documents]
        sources = [
            {
                "filename": filename,
                "pdf_id": resolved_pdf_id,
                "user_id": user_id,
                "page": int(doc.metadata.get("page", 0)) + 1,
                "doc_index": index,
                "content_length": len(doc.page_content),
            }
            for index, doc in enumerate(documents)
        ]

        # Embed in smaller batches with automatic retry/backoff for free-tier 429 limits.
        batch_size = 25
        vectors = self._embed_documents_with_retry(chunks, batch_size=batch_size)

        chunk_ids = [f"{resolved_pdf_id}_chunk_{i}" for i in range(len(chunks))]

        # Serialize ChromaDB writes to keep concurrent uploads safe.
        with self._chroma_write_lock:
            self.collection.delete(where={"pdf_id": resolved_pdf_id})
            for start in range(0, len(chunks), batch_size):
                end = start + batch_size
                self.collection.add(
                    ids=chunk_ids[start:end],
                    documents=chunks[start:end],
                    embeddings=vectors[start:end],
                    metadatas=sources[start:end],
                )

        return {
            "filename": filename,
            "pdf_id": resolved_pdf_id,
            "pages": len(pages),
            "chunks": len(chunks),
        }

    def delete_pdf_chunks(self, pdf_id, user_id):
        """Delete chunks belonging to one specific user's PDF without scanning the whole DB."""
        with self._chroma_write_lock:
            existing = self.collection.get(
                where={"$and": [{"pdf_id": pdf_id}, {"user_id": user_id}]},
                include=[],
            )
            chunk_ids = existing.get("ids") or []
            if chunk_ids:
                self.collection.delete(ids=chunk_ids)
        return len(chunk_ids)

    def _retrieve_sources(self, question, pdf_id, user_id, top_k=4, chunk_count=None):
        query_vector = self._embed_query_cached(question)

        candidate_k = max(top_k * 2, 10)
        if chunk_count is not None and chunk_count > 0:
            candidate_k = min(candidate_k, chunk_count)

        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=candidate_k,
            where={"$and": [{"pdf_id": pdf_id}, {"user_id": user_id}]},
            include=["documents", "metadatas", "distances"],
        )

        docs = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        if not docs:
            raise ValueError(
                "No indexed chunks found for the selected PDF. "
                "Please select or re-upload the PDF."
            )

        # Lightweight hybrid re-ranking: blend vector cosine similarity with
        # exact keyword overlap so specific names, numbers, and terms rank higher.
        query_tokens = _tokenize(question)
        scored_items = []

        for chunk, metadata, distance in zip(docs, metadatas, distances):
            vector_score = float(1.0 - distance)
            if query_tokens:
                chunk_tokens = _tokenize(chunk)
                lexical_score = len(query_tokens & chunk_tokens) / len(query_tokens)
                combined_score = 0.80 * vector_score + 0.20 * lexical_score
            else:
                combined_score = vector_score

            scored_items.append({
                "filename": metadata.get("filename", ""),
                "page": metadata.get("page", 1),
                "doc_index": metadata.get("doc_index", 0),
                "text": chunk,
                "score": vector_score,
                "_rank_score": combined_score,
            })

        scored_items.sort(key=lambda item: item["_rank_score"], reverse=True)
        selected = scored_items[:top_k]

        # Order selected chunks naturally by page/position for cleaner LLM reading.
        selected.sort(key=lambda item: (item["page"], item["doc_index"]))

        return [
            {
                "filename": item["filename"],
                "page": item["page"],
                "text": item["text"],
                "score": round(item["score"], 4),
            }
            for item in selected
        ]

    def _build_messages(self, question, sources, chat_history=None):
        context = "\n\n".join(
            f"[Page {source['page']}] {source['text']}"
            for source in sources
        )

        messages = [
            SystemMessage(
                content=(
                    "You are DocuMind, a fast and accurate PDF question-answering assistant. "
                    "Answer using only the supplied PDF context (and prior conversation turns only to resolve references like 'it', 'that', or 'point 2').\n\n"
                    "Rules:\n"
                    "1. Be accurate and include all key points from the context that directly answer the question.\n"
                    "2. Cite relevant page numbers inline when helpful (e.g., [Page 3]).\n"
                    "3. For 'list' or 'compare' questions, cover all relevant items or differences found in the context.\n"
                    "4. For 'explain' questions, explain clearly in simple language.\n"
                    "5. Never invent facts or add outside knowledge.\n"
                    "6. If the context only partially answers the question, state what is missing.\n"
                    "7. If the answer is not in the context, say you could not find it in the provided PDF.\n"
                    "8. Match detail to the question without unnecessary filler."
                )
            )
        ]

        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    # Keep prior assistant context compact for lower token latency.
                    compact = content[:1000]
                    messages.append(AIMessage(content=compact))

        messages.append(
            HumanMessage(
                content=(
                    f"PDF context:\n{context}\n\n"
                    f"Question: {question}"
                )
            )
        )

        return messages

    def prepare_answer(self, question, pdf_id, user_id, top_k=4, chunk_count=None, chat_history=None):
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a question.")
        if not pdf_id or not user_id:
            raise ValueError("Please select or upload a PDF before asking a question.")

        sources = self._retrieve_sources(
            cleaned_question,
            pdf_id=pdf_id,
            user_id=user_id,
            top_k=top_k,
            chunk_count=chunk_count,
        )
        messages = self._build_messages(cleaned_question, sources, chat_history=chat_history)
        return sources, messages

    def answer(self, question, pdf_id, user_id, top_k=4, chunk_count=None, chat_history=None):
        sources, messages = self.prepare_answer(
            question,
            pdf_id=pdf_id,
            user_id=user_id,
            top_k=top_k,
            chunk_count=chunk_count,
            chat_history=chat_history,
        )
        response = self.llm.invoke(messages)
        return {
            "answer": _extract_text(response.content),
            "sources": sources,
        }

    def generate_answer(self, messages):
        response = self.llm.invoke(messages)
        return _extract_text(response.content)

    def stream_tokens(self, messages):
        for chunk in self.llm.stream(messages):
            token = _extract_text(getattr(chunk, "content", ""))
            if token:
                yield token
