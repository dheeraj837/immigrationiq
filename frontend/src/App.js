import React, { useState, useRef, useEffect } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000/api";

// ─── Suggested questions ────────────────────────────────────────────────────
const SUGGESTIONS = [
  "What documents do I need for a green card application?",
  "How long does H-1B visa processing take?",
  "What is the difference between I-130 and I-485?",
  "Can I work while my EAD application is pending?",
  "What are the requirements for naturalization?",
];

// ─── Components ─────────────────────────────────────────────────────────────

function CitationCard({ citation, index }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="citation-card" onClick={() => setExpanded(!expanded)}>
      <div className="citation-header">
        <span className="citation-badge">{index + 1}</span>
        <span className="citation-source">{citation.source}</span>
        <span className="citation-method">{citation.retrieval_method}</span>
        <span className="citation-toggle">{expanded ? "▲" : "▼"}</span>
      </div>
      {expanded && (
        <div className="citation-preview">
          <p>{citation.preview}</p>
          <small>Relevance score: {citation.rerank_score.toFixed(3)}</small>
        </div>
      )}
    </div>
  );
}

function Message({ msg }) {
  return (
    <div className={`message message--${msg.role}`}>
      <div className="message-bubble">
        <ReactMarkdown>{msg.content}</ReactMarkdown>
      </div>
      {msg.citations && msg.citations.length > 0 && (
        <div className="citations-panel">
          <p className="citations-title">
            📄 {msg.citations.length} source{msg.citations.length > 1 ? "s" : ""} retrieved
          </p>
          {msg.citations.map((c, i) => (
            <CitationCard key={i} citation={c} index={i} />
          ))}
        </div>
      )}
    </div>
  );
}

function UploadPanel({ onIngested }) {
  const [uploading, setUploading] = useState(false);
  const [status, setStatus] = useState(null);
  const fileRef = useRef();

  const handleUpload = async (e) => {
    const files = Array.from(e.target.files);
    if (!files.length) return;
    setUploading(true);
    setStatus(null);
    try {
      const form = new FormData();
      files.forEach((f) => form.append("files", f));
      const res = await axios.post(`${API_BASE}/ingest`, form);
      setStatus({ ok: true, msg: `✓ ${res.data.message} (${res.data.chunks_indexed} chunks indexed)` });
      onIngested();
    } catch (err) {
      setStatus({ ok: false, msg: `Upload failed: ${err.response?.data?.detail || err.message}` });
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="upload-panel">
      <p className="upload-label">Upload USCIS PDFs</p>
      <button className="upload-btn" onClick={() => fileRef.current.click()} disabled={uploading}>
        {uploading ? "Uploading…" : "+ Add Documents"}
      </button>
      <input ref={fileRef} type="file" accept=".pdf" multiple hidden onChange={handleUpload} />
      {status && (
        <p className={`upload-status ${status.ok ? "ok" : "err"}`}>{status.msg}</p>
      )}
    </div>
  );
}

// ─── Main App ────────────────────────────────────────────────────────────────

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);
  const bottomRef = useRef();

  const checkHealth = async () => {
    try {
      const res = await axios.get(`${API_BASE}/health`);
      setHealth(res.data);
    } catch {
      setHealth(null);
    }
  };

  useEffect(() => {
    checkHealth();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async (question) => {
    const q = (question || input).trim();
    if (!q || loading) return;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/query`, { question: q });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.data.answer,
          citations: res.data.citations,
          chunks_used: res.data.chunks_used,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Sorry, an error occurred: ${err.response?.data?.detail || err.message}`,
          citations: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      {/* ── Sidebar ── */}
      <aside className="sidebar">
        <div className="sidebar-logo">
          <span className="logo-icon">🏛</span>
          <div>
            <h1>ImmigrationIQ</h1>
            <p>USCIS Document Assistant</p>
          </div>
        </div>

        <div className="health-badge">
          {health ? (
            <>
              <span className="dot dot--green" />
              <span>{health.collection_size} chunks indexed</span>
            </>
          ) : (
            <>
              <span className="dot dot--red" />
              <span>Backend offline</span>
            </>
          )}
        </div>

        <UploadPanel onIngested={checkHealth} />

        <div className="suggestions">
          <p className="suggestions-label">Try asking</p>
          {SUGGESTIONS.map((s, i) => (
            <button key={i} className="suggestion-btn" onClick={() => sendMessage(s)}>
              {s}
            </button>
          ))}
        </div>

        <div className="sidebar-footer">
          <p>Built with RAG + Claude API</p>
          <p>Phase 1 of 3</p>
        </div>
      </aside>

      {/* ── Main chat ── */}
      <main className="chat-area">
        <div className="chat-messages">
          {messages.length === 0 && (
            <div className="empty-state">
              <div className="empty-icon">⚖️</div>
              <h2>Ask about U.S. immigration</h2>
              <p>Upload USCIS PDFs in the sidebar, then ask any question.<br />Every answer is grounded in the documents with citations.</p>
            </div>
          )}

          {messages.map((msg, i) => (
            <Message key={i} msg={msg} />
          ))}

          {loading && (
            <div className="message message--assistant">
              <div className="message-bubble loading-bubble">
                <span /><span /><span />
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        <div className="chat-input-row">
          <input
            className="chat-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && sendMessage()}
            placeholder="Ask a question about USCIS forms, visas, green cards…"
            disabled={loading}
          />
          <button
            className="send-btn"
            onClick={() => sendMessage()}
            disabled={loading || !input.trim()}
          >
            Send
          </button>
        </div>
      </main>
    </div>
  );
}
