import { useEffect, useRef, useState } from "react";
import { API_BASE_URL, transcribeClip } from "./api.js";

const SpeechRecognition =
  typeof window !== "undefined" && (window.SpeechRecognition || window.webkitSpeechRecognition);

function pickMimeType() {
  const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
  return types.find((t) => window.MediaRecorder?.isTypeSupported(t)) || "";
}

function speak(text) {
  if (!text || !window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

export default function App() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const recognitionRef = useRef(null);

  const [camError, setCamError] = useState("");
  const [recording, setRecording] = useState(false);
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [messages, setMessages] = useState([]); // {from: "me"|"them", raw?, text, time?}
  const [error, setError] = useState("");

  useEffect(() => {
    navigator.mediaDevices
      ?.getUserMedia({ video: { width: 640, height: 480, frameRate: 25 }, audio: false })
      .then((stream) => {
        streamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;
      })
      .catch((e) => setCamError(`Camera unavailable: ${e.message}`));
    return () => streamRef.current?.getTracks().forEach((t) => t.stop());
  }, []);

  function history() {
    return messages.map((m) => m.text).slice(-5);
  }

  function startRecording() {
    if (!streamRef.current) return;
    setError("");
    chunksRef.current = [];
    const mimeType = pickMimeType();
    const rec = new MediaRecorder(streamRef.current, mimeType ? { mimeType } : undefined);
    rec.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data);
    rec.onstop = () => send(new Blob(chunksRef.current, { type: rec.mimeType || "video/webm" }));
    rec.start();
    recorderRef.current = rec;
    setRecording(true);
  }

  function stopRecording() {
    recorderRef.current?.stop();
    setRecording(false);
  }

  async function send(blob) {
    setBusy(true);
    try {
      const { raw, corrected, time_taken } = await transcribeClip(blob, history());
      setMessages((m) => [...m, { from: "me", raw, text: corrected, time: time_taken }]);
      speak(corrected);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  function toggleListen() {
    if (!SpeechRecognition) return;
    if (listening) {
      recognitionRef.current?.stop();
      return;
    }
    const rec = new SpeechRecognition();
    rec.lang = "en-US";
    rec.interimResults = false;
    rec.onresult = (e) => {
      const text = Array.from(e.results).map((r) => r[0].transcript).join(" ").trim();
      if (text) setMessages((m) => [...m, { from: "them", text }]);
    };
    rec.onerror = (e) => setError(`Listen error: ${e.error}`);
    rec.onend = () => setListening(false);
    rec.start();
    recognitionRef.current = rec;
    setListening(true);
  }

  return (
    <div className="app">
      <header>
        <h1>VocaSight</h1>
        <span className="api">API: {API_BASE_URL}</span>
      </header>

      <main>
        <section className="camera">
          {camError ? <p className="error">{camError}</p> : <video ref={videoRef} autoPlay playsInline muted />}
          <div className="controls">
            <button
              className={recording ? "stop" : "start"}
              onClick={recording ? stopRecording : startRecording}
              disabled={!!camError || busy}
            >
              {recording ? "Stop" : busy ? "Transcribing…" : "Start"}
            </button>
            <button onClick={toggleListen} disabled={!SpeechRecognition} title={SpeechRecognition ? "" : "SpeechRecognition not supported in this browser"}>
              {listening ? "Stop listening" : "Listen"}
            </button>
          </div>
          {error && <p className="error">{error}</p>}
        </section>

        <section className="chat">
          {messages.length === 0 && <p className="empty">Press Start, mouth a sentence, then Stop.</p>}
          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.from}`}>
              <div className="text">{m.text}</div>
              {m.from === "me" && (
                <div className="meta">
                  raw: “{m.raw}” · {m.time?.toFixed(2)}s
                  <button className="link" onClick={() => speak(m.text)}>🔊</button>
                </div>
              )}
              {m.from === "them" && <div className="meta">heard</div>}
            </div>
          ))}
        </section>
      </main>
    </div>
  );
}
