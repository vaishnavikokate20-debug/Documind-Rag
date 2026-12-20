from collections import OrderedDict
import math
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

BROAD_QUERY_TERMS = frozenset({
    "all", "list", "compare", "comparison", "difference", "differences",
    "summarize", "summary", "overview", "everything", "types", "features",
    "advantages", "disadvantages", "benefits", "limitations", "many",
    "count", "total", "questions", "topics", "points", "steps", "sections",
})

FOLLOWUP_TERMS = frozenset({
    "it", "its", "this", "that", "those", "these", "them", "they", "above",
    "previous", "more", "further", "elaborate", "example", "examples",
    "else", "same", "also", "again", "next", "continue", "detail", "details",
})

FULL_DOC_CHUNK_THRESHOLD = 14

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


def _extract_retry_delay(exc: Exception, default: float = 10.0) -> float:
    match = RETRY_DELAY_PATTERN.search(str(exc))
    if match:
        return float(match.group(1)) + 1.0
    return default


def _tokenize(text):
    return {
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if (len(token) > 1 or token.isdigit()) and token not in STOPWORDS
    }


def _clean_pdf_text(text):
    cleaned = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_broad_question(question):
    words = set(TOKEN_PATTERN.findall(question.lower()))
    return bool(words & BROAD_QUERY_TERMS) or "how many" in question.lower()


def _build_retrieval_query(question, chat_history=None):
    if not chat_history:
        return question

    words = set(TOKEN_PATTERN.findall(question.lower()))
    if not (words & FOLLOWUP_TERMS):
        return question

    for turn in reversed(chat_history):
        if turn.get("role") == "user":
            prev = (turn.get("content") or "").strip()
            if prev and prev.lower() != question.lower():
                return f"{prev} {question}"
            break

    return question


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

        # Use balanced 'medium' reasoning effort on gpt-oss models so answers
        # stay accurate (especially for counting, comparisons, and multi-point facts)
        # while streaming tokens keeps perceived latency low.
        if "gpt-oss" in groq_model.lower():
            llm_kwargs["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "medium")

        try:
            self.llm = ChatGroq(**llm_kwargs)
        except TypeError:
            llm_kwargs.pop("reasoning_effort", None)
            self.llm = ChatGroq(**llm_kwargs)

        # Focused sentence-aware chunks improve embedding precision and recall
        # while batching + 429 retry keeps uploads resilient on Gemini Free Tier.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1100,
            chunk_overlap=220,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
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

    def _embed_documents_with_retry(self, chunks, batch_size=50, max_retries=1):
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
                    delay = _extract_retry_delay(exc, default=15.0)
                    # Never sleep longer than 15s inside an HTTP request so Render's
                    # reverse proxy doesn't time out and drop CORS headers.
                    if attempt >= max_retries or delay > 15.0:
                        wait_hint = max(10, min(int(round(delay)), 65))
                        raise EmbeddingRateLimitError(
                            "Gemini's free-tier embedding limit (100 chunks/minute) was reached. "
                            f"Please wait about {wait_hint} seconds and try uploading again."
                        ) from exc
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

        for page in pages:
            page.page_content = _clean_pdf_text(page.page_content or "")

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

        # Embed in batches with bounded retry/backoff for free-tier 429 limits.
        batch_size = 50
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

    def _get_all_pdf_sources(self, pdf_id, user_id):
        result = self.collection.get(
            where={"$and": [{"pdf_id": pdf_id}, {"user_id": user_id}]},
            include=["documents", "metadatas"],
        )
        docs = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if not docs:
            return []

        items = [
            {
                "filename": metadata.get("filename", ""),
                "page": metadata.get("page", 1),
                "doc_index": metadata.get("doc_index", 0),
                "text": chunk,
                "score": 1.0,
            }
            for chunk, metadata in zip(docs, metadatas)
        ]
        items.sort(key=lambda item: (item["page"], item["doc_index"]))
        return [
            {
                "filename": item["filename"],
                "page": item["page"],
                "text": item["text"],
                "score": item["score"],
            }
            for item in items
        ]

    def _retrieve_sources(self, question, pdf_id, user_id, top_k=6, chunk_count=None, chat_history=None):
        # For short PDFs, pass every chunk in natural page order for 100% recall
        # (fixes counting, listing, summarizing, and exact-detail questions completely).
        if chunk_count is not None and 0 < chunk_count <= FULL_DOC_CHUNK_THRESHOLD:
            full_sources = self._get_all_pdf_sources(pdf_id, user_id)
            if full_sources:
                return full_sources

        retrieval_query = _build_retrieval_query(question, chat_history=chat_history)
        query_vector = self._embed_query_cached(retrieval_query)

        effective_top_k = max(top_k, 8) if _is_broad_question(question) else top_k
        candidate_k = max(effective_top_k * 3, 20)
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

        # If the vector query returned a small PDF after all, keep everything in order.
        if len(docs) <= effective_top_k:
            selected = [
                {
                    "filename": metadata.get("filename", ""),
                    "page": metadata.get("page", 1),
                    "doc_index": metadata.get("doc_index", 0),
                    "text": chunk,
                    "score": float(1.0 - distance),
                }
                for chunk, metadata, distance in zip(docs, metadatas, distances)
            ]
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

        # IDF-weighted hybrid re-ranking: combines cosine similarity with rare
        # keyword matches, exact numbers, and exact short-phrase matches.
        query_tokens = _tokenize(retrieval_query)
        question_lower = " ".join(question.lower().split())
        chunk_token_sets = [_tokenize(chunk) for chunk in docs]

        num_docs = len(docs)
        idf = {}
        if query_tokens:
            for token in query_tokens:
                df = sum(1 for token_set in chunk_token_sets if token in token_set)
                idf[token] = math.log((num_docs + 1.0) / (df + 1.0)) + 1.0
            max_idf_sum = sum(idf.values()) or 1.0
        else:
            max_idf_sum = 1.0

        scored_items = []
        for chunk, metadata, distance, chunk_tokens in zip(
            docs, metadatas, distances, chunk_token_sets
        ):
            vector_score = float(1.0 - distance)
            if query_tokens:
                matched_idf = sum(idf[t] for t in (query_tokens & chunk_tokens))
                lexical_score = matched_idf / max_idf_sum
                phrase_bonus = (
                    0.08
                    if len(question_lower) >= 6 and question_lower in chunk.lower()
                    else 0.0
                )
                combined_score = 0.72 * vector_score + 0.28 * lexical_score + phrase_bonus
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
        selected = scored_items[:effective_top_k]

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
                    "You are DocuMind, a highly accurate PDF question-answering assistant. "
                    "Answer the user's question strictly using ONLY the supplied PDF context "
                    "(use prior conversation turns only to resolve references like 'it', 'that', or 'point 2').\n\n"
                    "Follow these rules carefully:\n"
                    "1. Double-check all facts, names, dates, formulas, and counts against the PDF context before answering.\n"
                    "2. Include ALL important points from the context that directly answer the question; do not stop after the first point.\n"
                    "3. Preserve exact terminology, numbers, and wording from the PDF when precision matters.\n"
                    "4. Cite relevant page numbers inline (e.g., [Page 3]).\n"
                    "5. For 'list' questions, include every relevant item present in the context.\n"
                    "6. For 'compare' questions, cover all relevant differences and similarities in the context.\n"
                    "7. For 'explain' questions, give a clear, thorough explanation in simple language.\n"
                    "8. Never invent facts, guess missing values, or add outside knowledge.\n"
                    "9. If the context contains only part of the answer, state clearly what is present and what is missing.\n"
                    "10. If the answer is not supported by the context, say clearly that you could not find it in the provided PDF.\n"
                    "11. Match the level of detail to the question."
                )
            )
        ]

        if chat_history:
            trimmed = chat_history[-6:]
            for idx, turn in enumerate(trimmed):
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    if "could not find" in content.lower():
                        continue
                    limit = 1800 if idx >= len(trimmed) - 2 else 800
                    messages.append(AIMessage(content=content[:limit]))

        messages.append(
            HumanMessage(
                content=(
                    f"PDF context:\n{context}\n\n"
                    f"Question: {question}"
                )
            )
        )

        return messages

    def prepare_answer(self, question, pdf_id, user_id, top_k=6, chunk_count=None, chat_history=None):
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
            chat_history=chat_history,
        )
        messages = self._build_messages(cleaned_question, sources, chat_history=chat_history)
        return sources, messages

    def answer(self, question, pdf_id, user_id, top_k=6, chunk_count=None, chat_history=None):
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
