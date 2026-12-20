import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./App.css";

const API_URL =
  import.meta.env.VITE_API_URL || "https://documind-rag-q27z.onrender.com";

const USER_ID_KEY = "documind_user_id";
const ACTIVE_PDF_KEY = "documind_active_pdf_id";
const USER_ID_PATTERN = /^[A-Za-z0-9_-]{8,128}$/;

function generateUserId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.getRandomValues === "function"
  ) {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join(
      ""
    );
  }
  return `user_${Date.now()}_${Math.random().toString(36).slice(2, 12)}`;
}

function getOrCreateUserId() {
  try {
    const existing = localStorage.getItem(USER_ID_KEY);
    if (existing && USER_ID_PATTERN.test(existing)) {
      return existing;
    }
    const created = generateUserId();
    localStorage.setItem(USER_ID_KEY, created);
    return created;
  } catch {
    return generateUserId();
  }
}

function getSavedActivePdfId() {
  try {
    return localStorage.getItem(ACTIVE_PDF_KEY) || "";
  } catch {
    return "";
  }
}

function saveActivePdfId(pdfId) {
  try {
    if (pdfId) {
      localStorage.setItem(ACTIVE_PDF_KEY, pdfId);
    } else {
      localStorage.removeItem(ACTIVE_PDF_KEY);
    }
  } catch {
    // Ignore storage quota/privacy mode errors.
  }
}

function App() {
  const userId = useMemo(() => getOrCreateUserId(), []);
  const fileInputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [activePdfId, setActivePdfId] = useState("");
  const [documentName, setDocumentName] = useState("");
  const [pdfHistory, setPdfHistory] = useState([]);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [activatingPdfId, setActivatingPdfId] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");

  const apiFetch = useCallback(
    async (path, options = {}) => {
      const headers = new Headers(options.headers || {});
      headers.set("X-User-Id", userId);

      const attemptFetch = () =>
        fetch(`${API_URL}${path}`, {
          ...options,
          headers,
        });

      try {
        return await attemptFetch();
      } catch (err) {
        if (err instanceof TypeError) {
          // Retry once after a brief pause in case the backend is waking up or restarting.
          await new Promise((resolve) => setTimeout(resolve, 2000));
          try {
            return await attemptFetch();
          } catch (retryErr) {
            if (retryErr instanceof TypeError) {
              throw new Error(
                "Could not reach the backend server. It may be waking up or restarting — please wait a few seconds and try again."
              );
            }
            throw retryErr;
          }
        }
        throw err;
      }
    },
    [userId]
  );

  useEffect(() => {
    let cancelled = false;

    async function loadInitialState() {
      try {
        const response = await apiFetch("/api/history");
        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.detail || "Could not load PDF history.");
        }

        const history = data.history || [];
        if (cancelled) return;
        setPdfHistory(history);

        const savedPdfId = getSavedActivePdfId();
        if (!savedPdfId) return;

        const matchingPdf = history.find((item) => item.id === savedPdfId);
        if (!matchingPdf) {
          saveActivePdfId("");
          return;
        }

        setActivePdfId(matchingPdf.id);
        setDocumentName(matchingPdf.filename);

        const chatsResponse = await apiFetch(
          `/api/history/${matchingPdf.id}/chats`
        );
        if (!chatsResponse.ok || cancelled) return;

        const chatsData = await chatsResponse.json();
        if (cancelled) return;

        const savedMessages = chatsData.messages || [];
        setMessages(
          savedMessages.length > 0
            ? savedMessages
            : [
                {
                  role: "assistant",
                  content: `Welcome back! "${matchingPdf.filename}" is ready. Ask a question to continue.`,
                },
              ]
        );
      } catch (err) {
        console.error("Failed to load initial state:", err);
      }
    }

    loadInitialState();

    return () => {
      cancelled = true;
    };
  }, [apiFetch]);

  async function activatePdf(pdf) {
    if (activatingPdfId || uploading || loading) return;
    setError("");
    setActivatingPdfId(pdf.id);

    try {
      const response = await apiFetch(`/api/history/${pdf.id}/activate`, {
        method: "POST",
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not activate this PDF.");
      }

      const resolvedName = data.filename || pdf.filename;
      setActivePdfId(pdf.id);
      setDocumentName(resolvedName);
      saveActivePdfId(pdf.id);
      setFile(null);

      const savedMessages = data.messages || [];
      setMessages(
        savedMessages.length > 0
          ? savedMessages
          : [
              {
                role: "assistant",
                content: `I've activated "${resolvedName}". You can now ask questions about this PDF.`,
              },
            ]
      );
    } catch (err) {
      setError(err.message || "Could not connect to the backend.");
    } finally {
      setActivatingPdfId("");
    }
  }

  async function deletePdf(pdf, event) {
    event.stopPropagation();

    const confirmed = window.confirm(
      `Are you sure you want to delete "${pdf.filename}"?`
    );

    if (!confirmed) return;

    setError("");

    try {
      const response = await apiFetch(`/api/history/${pdf.id}`, {
        method: "DELETE",
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not delete this PDF.");
      }

      setPdfHistory((previous) =>
        previous.filter((item) => item.id !== pdf.id)
      );

      if (activePdfId === pdf.id) {
        setActivePdfId("");
        setDocumentName("");
        setMessages([]);
        setQuestion("");
        saveActivePdfId("");
      }
    } catch (err) {
      setError(err.message || "Could not connect to the backend.");
    }
  }

  async function startNewConversation() {
    setError("");
    setQuestion("");
    setFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }

    if (activePdfId) {
      try {
        await apiFetch(`/api/history/${activePdfId}/chats`, {
          method: "DELETE",
        });
      } catch (err) {
        console.error("Could not clear chat history:", err);
      }
    }

    setMessages([]);
  }

  async function uploadPdf() {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    setUploading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await apiFetch("/api/upload", {
        method: "POST",
        body: formData,
      });

      const data = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          data?.detail ||
            (response.status === 429
              ? "The AI service is temporarily busy. Please wait about a minute and try again."
              : `PDF upload failed (HTTP ${response.status}). Please try again.`)
        );
      }

      if (!data?.id) {
        throw new Error("Unexpected response from server while processing PDF.");
      }

      const resolvedName = data.filename || file.name;
      setActivePdfId(data.id);
      setDocumentName(resolvedName);
      saveActivePdfId(data.id);

      setMessages([
        {
          role: "assistant",
          content: `I've processed "${resolvedName}". You can now ask questions about your PDF.`,
        },
      ]);

      setPdfHistory((previous) => [
        {
          id: data.id,
          filename: resolvedName,
          uploaded_at: data.uploaded_at,
          pages: data.pages,
          chunks: data.chunks,
        },
        ...previous.filter((item) => item.id !== data.id),
      ]);

      setFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    } catch (err) {
      setError(err.message || "Cannot connect to the backend.");
    } finally {
      setUploading(false);
    }
  }

  async function sendQuestion(event) {
    event.preventDefault();

    const text = question.trim();
    if (!text || !activePdfId || loading) return;

    setError("");
    setQuestion("");
    const assistantMsgId = `assistant_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setMessages((previous) => [
      ...previous,
      { role: "user", content: text },
    ]);
    setLoading(true);
    setStreaming(false);

    const upsertAssistant = (updater) => {
      setMessages((previous) => {
        const existingIndex = previous.findIndex(
          (item) => item.id === assistantMsgId
        );
        if (existingIndex === -1) {
          return [
            ...previous,
            updater({
              id: assistantMsgId,
              role: "assistant",
              content: "",
              sources: [],
            }),
          ];
        }
        const next = [...previous];
        next[existingIndex] = updater(next[existingIndex]);
        return next;
      });
    };

    try {
      const response = await apiFetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, pdf_id: activePdfId }),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || "Could not get an answer.");
      }

      if (!response.body) {
        const data = await response.json();
        upsertAssistant((current) => ({
          ...current,
          content: data.answer || "",
          sources: data.sources || [],
        }));
        return;
      }

      setStreaming(true);

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      const handleEvent = (line) => {
        if (!line.trim()) return;
        const payload = JSON.parse(line);

        if (payload.type === "sources") {
          upsertAssistant((current) => ({
            ...current,
            sources: payload.sources || [],
          }));
        } else if (payload.type === "token") {
          upsertAssistant((current) => ({
            ...current,
            content: `${current.content}${payload.token || ""}`,
          }));
        } else if (payload.type === "done" && payload.answer !== undefined) {
          upsertAssistant((current) => ({
            ...current,
            content: payload.answer || current.content,
          }));
        } else if (payload.type === "error") {
          throw new Error(
            payload.detail || "Could not finish generating the answer."
          );
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          handleEvent(line);
        }
      }

      if (buffer.trim()) {
        handleEvent(buffer);
      }
    } catch (err) {
      setError(err.message || "Cannot connect to the backend.");
    } finally {
      setStreaming(false);
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">✦</div>
          <span>DocuMind</span>
        </div>

        <button className="new-chat" onClick={startNewConversation}>
          + New conversation
        </button>

        <div className="sidebar-label">YOUR DOCUMENT</div>
        <div className="document-card">
          <div className="pdf-icon">PDF</div>
          <div className="document-info">
            <strong>{documentName || "No document uploaded"}</strong>
            <span>
              {documentName ? "Ready to chat" : "Upload a PDF to begin"}
            </span>
          </div>
        </div>
        <div className="sidebar-label">PDF HISTORY</div>

        <div className="pdf-history-list">
          {pdfHistory.length === 0 ? (
            <p className="history-empty">No uploaded PDFs yet</p>
          ) : (
            pdfHistory.map((pdf) => (
              <div
                className={`history-document ${
                  activePdfId === pdf.id ? "active" : ""
                } ${activatingPdfId === pdf.id ? "activating" : ""}`}
                key={pdf.id}
                onClick={() => activatePdf(pdf)}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    activatePdf(pdf);
                  }
                }}
                title={`Open ${pdf.filename}`}
              >
                <div className="pdf-icon">PDF</div>

                <div className="document-info">
                  <strong title={pdf.filename}>{pdf.filename}</strong>
                  <span>
                    {activatingPdfId === pdf.id
                      ? "Opening..."
                      : `${pdf.pages} pages · ${pdf.chunks} chunks`}
                  </span>
                </div>
                <button
                  type="button"
                  className="delete-pdf-button"
                  onClick={(event) => deletePdf(pdf, event)}
                  title={`Delete ${pdf.filename}`}
                  aria-label={`Delete ${pdf.filename}`}
                >
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M3 6h18" />
                    <path d="M8 6V4h8v2" />
                    <path d="m19 6-1 14H6L5 6" />
                    <path d="M10 11v5M14 11v5" />
                  </svg>
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="status-dot" />
          <span>AI document assistant</span>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div>
            <div className="eyebrow">YOUR PERSONAL RESEARCH ASSISTANT</div>
            <h1>Chat with your documents</h1>
          </div>
          <div className="model-badge">
            <span className="status-dot" /> RAG Assistant
          </div>
        </header>

        <section className="workspace">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-symbol">✦</div>
              <h2>Your documents, understood.</h2>
              <p>
                Upload a PDF and ask questions. I'll find relevant passages and
                generate answers grounded in your document.
              </p>
            </div>
          ) : (
            <div className="conversation">
              {messages.map((message, index) => {
                const isStreamingLast =
                  streaming &&
                  message.role === "assistant" &&
                  index === messages.length - 1;
                return (
                  <article
                    className={`message ${message.role}`}
                    key={message.id || index}
                  >
                    <div className="avatar">
                      {message.role === "assistant" ? "✦" : "Y"}
                    </div>

                    <div className="message-body">
                      <div className="message-author">
                        {message.role === "assistant" ? "DocuMind" : "You"}
                      </div>

                      <div className="message-text">
                        {message.content}
                        {isStreamingLast && (
                          <span
                            className="streaming-cursor"
                            aria-hidden="true"
                          />
                        )}
                      </div>

                      {message.sources?.length > 0 && (
                        <details className="sources">
                          <summary>
                            Sources ({message.sources.length} passages)
                          </summary>

                          {message.sources.map((source, sourceIndex) => (
                            <div className="source-card" key={sourceIndex}>
                              <strong>
                                {source.filename || documentName} · Page{" "}
                                {source.page}
                              </strong>
                              <p>{source.text}</p>
                            </div>
                          ))}
                        </details>
                      )}
                    </div>
                  </article>
                );
              })}

              {loading && !streaming && (
                <div className="loading-message">
                  <span className="status-dot" />
                  <span>DocuMind is thinking</span>
                  <span className="typing-dots" aria-label="Loading">
                    <span>.</span>
                    <span>.</span>
                    <span>.</span>
                  </span>
                </div>
              )}
            </div>
          )}

          <div className="upload-panel upload-panel-compact">
            <h3>{activePdfId ? "Upload another PDF" : "Start with a PDF"}</h3>
            <p>
              {activePdfId
                ? "Choose another document to process."
                : "Select a PDF from your computer to begin."}
            </p>

            <label className="file-picker">
              Choose PDF
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                onChange={(event) => {
                  setFile(event.target.files?.[0] || null);
                  setError("");
                }}
              />
            </label>

            {file && <div className="selected-file">{file.name}</div>}

            <button
              className="upload-button"
              onClick={uploadPdf}
              disabled={!file || uploading}
            >
              {uploading ? "Processing PDF..." : "Upload and process"}
            </button>
          </div>

          {error && <div className="error-message">{error}</div>}
        </section>

        <footer className="composer-area">
          <form className="composer" onSubmit={sendQuestion}>
            <input
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder={
                activePdfId
                  ? "Ask a question about your PDF..."
                  : "Upload a PDF to start asking questions..."
              }
              disabled={!activePdfId || loading}
            />
            <button
              type="submit"
              disabled={!activePdfId || !question.trim() || loading}
              aria-label="Send question"
            >
              ↑
            </button>
          </form>
        </footer>
      </main>
    </div>
  );
}

export default App;
