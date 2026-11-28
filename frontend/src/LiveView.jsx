import { useEffect, useRef, useState } from 'react'
import { API_URL, WS_URL } from './api.js'
import { playAlarm, unlockAudio } from './alarm.js'

const FPS = 15
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

// Download one image and turn it into a "data:image/jpeg;base64,..." string, like the webcam canvas.
async function fetchAsDataURL(url) {
  const blob = await (await fetch(url)).blob()
  return new Promise((resolve) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result)
    reader.readAsDataURL(blob)
  })
}

// Live demo: webcam -> backend over WebSocket -> mouth crop + predicted phrase.
export default function LiveView({ health }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const wsRef = useRef(null)
  const waitingRef = useRef(false) // true while a frame is "in flight" (simple back-pressure)

  const [connected, setConnected] = useState(false)
  const [cameraError, setCameraError] = useState(null)
  const [mode, setMode] = useState('ptt') // 'ptt' (push-to-talk) or 'sliding'
  const [recording, setRecording] = useState(false)
  const [preview, setPreview] = useState(null) // { image, faceFound, buffered }
  const [result, setResult] = useState(null) // latest prediction
  const [message, setMessage] = useState(null) // errors / hints from the backend
  const [history, setHistory] = useState([])
  const [emergency, setEmergency] = useState(null) // phrase that triggered the alert

  // Test clips: held-out MIRACL-VC1 speakers, streamed through the same WebSocket.
  const [testClips, setTestClips] = useState([])
  const [selectedClip, setSelectedClip] = useState('')
  const [playingClip, setPlayingClip] = useState(null) // clip being streamed
  const [clipFrame, setClipFrame] = useState(null) // current frame shown instead of the webcam
  const playingRef = useRef(false) // pauses the webcam sender while a clip plays
  const truthRef = useRef(null) // true label of the clip whose prediction we are waiting for

  useEffect(() => {
    fetch(`${API_URL}/test-clips`)
      .then((r) => r.json())
      .then((d) => {
        setTestClips(d.clips || [])
        if (d.clips?.length) setSelectedClip(d.clips[0].id)
      })
      .catch(() => setTestClips([]))
  }, [])

  // ---- 1. Start the webcam ----
  useEffect(() => {
    let stream
    navigator.mediaDevices
      .getUserMedia({ video: { width: 640, height: 480 }, audio: false })
      .then((s) => {
        stream = s
        videoRef.current.srcObject = s
      })
      .catch((e) => setCameraError(`Camera not available: ${e.message}`))
    return () => stream?.getTracks().forEach((t) => t.stop())
  }, [])

  // ---- 2. Connect to the backend (and reconnect if it drops) ----
  useEffect(() => {
    let closed = false
    let retry
    function connect() {
      const ws = new WebSocket(WS_URL)
      wsRef.current = ws
      ws.onopen = () => { setConnected(true); waitingRef.current = false }
      ws.onclose = () => {
        setConnected(false)
        if (!closed) retry = setTimeout(connect, 2000)
      }
      ws.onmessage = (event) => handleMessage(JSON.parse(event.data))
    }
    connect()
    return () => { closed = true; clearTimeout(retry); wsRef.current?.close() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ---- 3. Send ~15 frames per second as base64 JPEG ----
  useEffect(() => {
    const timer = setInterval(() => {
      const ws = wsRef.current
      const video = videoRef.current
      if (!ws || ws.readyState !== WebSocket.OPEN || !video || video.readyState < 2) return
      if (playingRef.current) return // a test clip is using the pipeline
      if (waitingRef.current) return // backend still busy with the previous frame
      const canvas = canvasRef.current
      canvas.width = 640
      canvas.height = 480
      canvas.getContext('2d').drawImage(video, 0, 0, 640, 480)
      waitingRef.current = true
      ws.send(JSON.stringify({ type: 'frame', image: canvas.toDataURL('image/jpeg', 0.7) }))
    }, 1000 / FPS)
    return () => clearInterval(timer)
  }, [])

  function send(obj) {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj))
  }

  function handleMessage(msg) {
    if (msg.type === 'preview') {
      waitingRef.current = false
      setPreview({ image: msg.mouth_crop_preview, faceFound: msg.face_found, buffered: msg.buffered })
    } else if (msg.type === 'prediction') {
      if (truthRef.current) {
        // This prediction belongs to a test clip: attach its true label.
        msg = { ...msg, true_label: truthRef.current, correct: msg.phrase === truthRef.current }
        truthRef.current = null
      }
      setResult(msg)
      setMessage(null)
      setHistory((h) => [{ time: new Date(), ...msg }, ...h].slice(0, 50))
      if (msg.is_emergency) {
        setEmergency(msg.phrase)
        playAlarm(3)
      }
    } else if (msg.type === 'error') {
      truthRef.current = null
      setMessage(msg.message)
    }
  }

  // ---- Test clips: stream a clip's frames exactly like webcam frames, inside start/stop ----
  async function waitUntilFree() {
    while (waitingRef.current) await sleep(5) // wait for the previous frame's preview
  }

  async function playClip(clip) {
    if (!clip || playingRef.current || !connected) return
    unlockAudio()
    playingRef.current = true
    setPlayingClip(clip)
    setMessage(null)
    setRecording(false)
    if (mode !== 'ptt') changeMode('ptt') // test clips use push-to-talk
    try {
      const urls = Array.from({ length: clip.n_frames }, (_, i) => `${API_URL}/test-clips/${clip.id}/${i}`)
      const frames = await Promise.all(urls.map(fetchAsDataURL))
      await waitUntilFree()
      truthRef.current = clip.label
      send({ type: 'start' })
      for (const frame of frames) {
        setClipFrame(frame)
        await waitUntilFree()
        waitingRef.current = true
        send({ type: 'frame', image: frame })
        await sleep(1000 / FPS)
      }
      await waitUntilFree()
      send({ type: 'stop' })
    } catch (e) {
      truthRef.current = null
      setMessage(`Could not play test clip: ${e.message}`)
    } finally {
      playingRef.current = false
      setTimeout(() => { setPlayingClip(null); setClipFrame(null) }, 1500) // keep the last frame briefly
    }
  }

  function playSelected() {
    playClip(testClips.find((c) => c.id === selectedClip))
  }
  function playRandom() {
    if (!testClips.length) return
    const clip = testClips[Math.floor(Math.random() * testClips.length)]
    setSelectedClip(clip.id)
    playClip(clip)
  }

  // ---- Controls ----
  function start() {
    unlockAudio() // so the alarm is allowed to play later
    setMessage(null)
    setRecording(true)
    send({ type: 'start' })
  }
  function stop() {
    setRecording(false)
    send({ type: 'stop' })
  }
  function changeMode(m) {
    unlockAudio()
    setMode(m)
    setRecording(false)
    send({ type: 'mode', mode: m })
  }
  function replay() {
    if (!result) return
    if (connected && health?.tts) {
      send({ type: 'speak', text: result.phrase }) // speak through pyttsx3 on the server
    } else if ('speechSynthesis' in window) {
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(result.phrase)) // browser fallback
    }
  }

  const pct = (x) => `${Math.round(x * 100)}%`

  return (
    <main>
      {emergency && (
        <div className="emergency" role="alert">
          <span>EMERGENCY: "{emergency}"</span>
          <button className="btn btn-light" onClick={() => setEmergency(null)}>Dismiss</button>
        </div>
      )}

      <div className="status-row">
        <span className={connected ? 'pill ok' : 'pill bad'}>
          {connected ? 'Connected to backend' : 'Backend not connected - retrying...'}
        </span>
        <fieldset className="mode">
          <legend>Mode</legend>
          <label>
            <input type="radio" name="mode" checked={mode === 'ptt'} onChange={() => changeMode('ptt')} />
            Push-to-talk
          </label>
          <label>
            <input type="radio" name="mode" checked={mode === 'sliding'} onChange={() => changeMode('sliding')} />
            Sliding window
          </label>
        </fieldset>
      </div>

      <section className="cams">
        <div className="panel">
          <h2>{playingClip ? `Test clip: speaker ${playingClip.speaker}, "${playingClip.label}", rep ${playingClip.rep}` : 'Webcam'}</h2>
          {playingClip && clipFrame && (
            <img className="video rec clip-frame" src={clipFrame} alt={`Test clip frame of ${playingClip.label}`} />
          )}
          {cameraError ? (!playingClip && <p className="error">{cameraError}</p>) : (
            <video ref={videoRef} autoPlay playsInline muted hidden={!!playingClip}
              className={recording ? 'video rec' : 'video'} />
          )}
          <canvas ref={canvasRef} hidden />
        </div>
        <div className="panel mouth-panel">
          <h2>Mouth crop</h2>
          {preview?.image ? (
            <img className={playingClip ? 'mouth no-mirror' : 'mouth'} alt="Cropped mouth region sent to the model"
              src={`data:image/jpeg;base64,${preview.image}`} />
          ) : (
            <div className="mouth placeholder">{preview ? 'No face found' : 'Waiting...'}</div>
          )}
          <p className="small">
            {preview?.faceFound ? 'Face found' : 'Face not found'}
            {(recording || mode === 'sliding') && preview ? ` - ${preview.buffered} frames buffered` : ''}
          </p>
        </div>
      </section>

      {mode === 'ptt' ? (
        <div className="controls">
          <button className="btn btn-start" onClick={start} disabled={recording || !connected}>Start</button>
          <button className="btn btn-stop" onClick={stop} disabled={!recording}>Stop</button>
          <p className="hint">Press Start, silently mouth one phrase, then press Stop.</p>
        </div>
      ) : (
        <p className="hint">Sliding window: just mouth phrases; predictions appear every ~0.5 s.</p>
      )}

      <section className="panel test-clips">
        <h2>Test clips (unseen MIRACL-VC1 speakers)</h2>
        {testClips.length === 0 ? (
          <p className="small">No test clips available (is the backend running and the dataset in place?).</p>
        ) : (
          <div className="test-row">
            <label htmlFor="clip-select" className="sr-only">Test clip</label>
            <select id="clip-select" value={selectedClip} onChange={(e) => setSelectedClip(e.target.value)}
              disabled={!!playingClip}>
              {testClips.map((c) => (
                <option key={c.id} value={c.id}>{c.label} - {c.speaker} - rep {c.rep}</option>
              ))}
            </select>
            <button className="btn btn-secondary" onClick={playSelected}
              disabled={!!playingClip || recording || !connected}>Play test clip</button>
            <button className="btn btn-secondary" onClick={playRandom}
              disabled={!!playingClip || recording || !connected}>Random test clip</button>
          </div>
        )}
      </section>

      {message && <p className="error" role="status">{message}</p>}

      <section className={`result ${result?.low_confidence ? 'low' : ''}`} aria-live="polite">
        {result ? (
          <>
            <div className="phrase">{result.phrase}</div>
            <div className="bar" role="meter" aria-valuemin={0} aria-valuemax={100}
              aria-valuenow={Math.round(result.confidence * 100)} aria-label="Confidence">
              <div className="bar-fill" style={{ width: pct(result.confidence) }} />
            </div>
            <div className="conf">Confidence {pct(result.confidence)}</div>
            {result.low_confidence && <div className="unsure">Not sure - try again</div>}
            {result.true_label && (
              <div className={result.correct ? 'truth correct' : 'truth wrong'}>
                {result.correct ? 'Correct' : 'Incorrect'} - true phrase: "{result.true_label}"
              </div>
            )}
            <ol className="top3">
              {result.top3.map((t) => <li key={t.phrase}>{t.phrase} <span>{pct(t.confidence)}</span></li>)}
            </ol>
            <button className="btn btn-secondary" onClick={replay}>Replay</button>
          </>
        ) : (
          <div className="phrase empty">No phrase yet</div>
        )}
      </section>

      <section className="history">
        <h2>Session history</h2>
        {history.length === 0 ? <p className="small">Nothing yet.</p> : (
          <table>
            <thead><tr><th>Time</th><th>Phrase</th><th>Confidence</th><th>Test clip truth</th></tr></thead>
            <tbody>
              {history.map((h, i) => (
                <tr key={i} className={h.low_confidence ? 'low' : h.is_emergency ? 'emerg' : ''}>
                  <td>{h.time.toLocaleTimeString()}</td>
                  <td>{h.phrase}{h.low_confidence ? ' (not sure)' : ''}{h.is_emergency ? ' (EMERGENCY)' : ''}</td>
                  <td>{pct(h.confidence)}</td>
                  <td>{h.true_label ? `${h.correct ? 'Correct' : 'Wrong'} ("${h.true_label}")` : '-'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  )
}
