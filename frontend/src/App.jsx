
import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import axios from "axios";
import {
  GraduationCap,
  MessageSquare,
  Image,
  Mic,
  Video,
  Send,
  Code2,
  Menu,
  Plus,
  BookOpen,
  Sparkles,
  Settings,
  User
} from "lucide-react";

import "./App.css";

const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const tutorModes = [
  {
    id: "text",
    title: "Text Tutor",
    description: "Ask questions and learn concepts",
    icon: MessageSquare
  },
  {
    id: "image",
    title: "Image Tutor",
    description: "Understand images and diagrams",
    icon: Image
  },
  {
    id: "audio",
    title: "Audio Tutor",
    description: "Learn through audio",
    icon: Mic
  },
  {
    id: "video",
    title: "Video Tutor",
    description: "Learn from video content",
    icon: Video
  },
  {
    id: "dsa",
    title: "DSA Tutor",
    description: "Learn Data Structures and Algorithms",
    icon: Code2
  }
];

function App() {
  const [activeMode, setActiveMode] = useState("text");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState([]);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  const activeTutor = tutorModes.find(
    (mode) => mode.id === activeMode
  );

  const handleSubmit = (event) => {
    event.preventDefault();

    if (!question.trim()) return;

    setIsLoading(true);
    setError("");
    setAnswer("");
    setSources([]);

    const request =
      activeMode === "dsa"
        ? axios.post(`${API_BASE_URL}/dsa/ask`, {
            question: question.trim(),
            top_k: 5
          })
        : activeMode === "text"
          ? axios.post(`${API_BASE_URL}/gpt/generate`, {
              prompt: question.trim()
            })
          : null;

    if (!request) {
      setError(`${activeTutor.title} frontend integration is not implemented yet.`);
      setIsLoading(false);
      return;
    }

    request
      .then(({ data }) => {
        setAnswer(activeMode === "dsa" ? data.answer : data.response);
        setSources(activeMode === "dsa" ? data.sources ?? [] : []);
        setQuestion("");
      })
      .catch((requestError) => {
        setError(
          requestError.response?.data?.detail ||
            "Unable to reach the tutor backend. Please try again."
        );
      })
      .finally(() => setIsLoading(false));
  };

  return (
    <div className="app-container">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <GraduationCap size={27} />
          </div>
          <h2>AI Tutor</h2>
        </div>

        <button className="new-chat-button">
          <Plus size={19} />
          New Learning Session
        </button>

        <div className="sidebar-section">
          <p className="sidebar-heading">LEARNING</p>

          {tutorModes.map((mode) => {
            const Icon = mode.icon;

            return (
              <button
                key={mode.id}
                className={`sidebar-link ${
                  activeMode === mode.id ? "active" : ""
                }`}
                onClick={() => setActiveMode(mode.id)}
              >
                <Icon size={19} />
                {mode.title}
              </button>
            );
          })}
        </div>

        <div className="sidebar-bottom">
          <button className="sidebar-link">
            <BookOpen size={19} />
            My Learning
          </button>

          <button className="sidebar-link">
            <Settings size={19} />
            Settings
          </button>

          <div className="user-profile">
            <div className="user-avatar">
              <User size={20} />
            </div>
            <div>
              <strong>Student</strong>
              <small>AI Tutor Account</small>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="top-header">
          <button className="mobile-menu">
            <Menu size={22} />
          </button>

          <div className="header-label">
            Your Personal Learning Assistant
          </div>

          <div className="status-label">
            <span></span>
            AI Tutor
          </div>
        </header>

        <section className="welcome-section">
          <div className="welcome-icon">
            <Sparkles size={25} />
          </div>

          <h1>Welcome to AI Tutor</h1>

          <p>
            Your intelligent learning companion.
            Ask questions, explore concepts and learn
            something new every day.
          </p>
        </section>

        <section className="tutor-section">
          <h2>Choose your learning mode</h2>

          <div className="tutor-grid">
            {tutorModes.map((mode) => {
              const Icon = mode.icon;

              return (
                <button
                  key={mode.id}
                  className={`tutor-card ${
                    activeMode === mode.id ? "selected" : ""
                  }`}
                  onClick={() => setActiveMode(mode.id)}
                >
                  <div className="card-icon">
                    <Icon size={25} />
                  </div>

                  <h3>{mode.title}</h3>
                  <p>{mode.description}</p>
                </button>
              );
            })}
          </div>
        </section>

        <section className="question-section">
          <div className="question-heading">
            <h2>{activeTutor.title}</h2>
            <p>{activeTutor.description}</p>
          </div>

          <form
            className="question-box"
            onSubmit={handleSubmit}
            aria-busy={isLoading}
          >
            <textarea
              placeholder={`Ask your ${activeTutor.title}...`}
              value={question}
              onChange={(event) =>
                setQuestion(event.target.value)
              }
              rows="3"
            />

            <div className="question-footer">
              <span>AI-powered learning experience</span>

              <button
                type="submit"
                disabled={!question.trim() || isLoading}
              >
                <Send size={17} />
                {isLoading ? "Thinking..." : "Ask Tutor"}
              </button>
            </div>
          </form>

          {error && <p className="tutor-error" role="alert">{error}</p>}
          {answer && (
            <div className="tutor-answer" role="status">
              <h3>AI Tutor Response</h3>
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {answer}
              </ReactMarkdown>
            </div>
          )}
          {sources.length > 0 && (
            <section className="tutor-sources" aria-label="DSA sources">
              <h3>Sources</h3>
              <ul>
                {sources.map((source) => (
                  <li key={source.record_id}>
                    <strong>{source.topic}</strong>
                    <span>{source.category} · {source.content_type}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </section>

        <footer className="main-footer">
          AI Tutor | Learn. Explore. Understand.
        </footer>
      </main>
    </div>
  );
}

export default App;
