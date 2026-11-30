import { useEffect, useState } from 'react'
import LiveView from './LiveView.jsx'
import EvalView from './EvalView.jsx'
import { API_URL } from './api.js'

// Top-level layout: header with tabs, then either the Live demo or the Evaluation dashboard.
export default function App() {
  const [tab, setTab] = useState('live')
  const [health, setHealth] = useState(null) // backend status (demo mode, classes, TTS)

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth(null))
  }, [])

  return (
    <div className="app">
      <header className="header">
        <h1>VocaSight</h1>
        <p className="tagline">Camera-only lip reading</p>
        <nav className="tabs" aria-label="Sections">
          <button className={tab === 'live' ? 'tab active' : 'tab'} aria-pressed={tab === 'live'}
            onClick={() => setTab('live')}>Live</button>
          <button className={tab === 'eval' ? 'tab active' : 'tab'} aria-pressed={tab === 'eval'}
            onClick={() => setTab('eval')}>Evaluation</button>
        </nav>
      </header>

      {health?.demo && (
        <div className="demo-note" role="note">
          Demo mode: no trained model was found, so predictions are random.
        </div>
      )}
      {(health?.stage === 'demo' || health?.stage === 'demo_miracl') && (
        <div className="demo-note" role="note">
          Quick demo model ({health.stage === 'demo_miracl' ? 'trained on MIRACL-VC1' : 'trained on own recordings'}):
          it only knows {health.classes.map((c) => `"${c}"`).join(', ')}.
        </div>
      )}

      {/* LiveView stays mounted so the webcam and history survive tab switches. */}
      <div hidden={tab !== 'live'}><LiveView health={health} /></div>
      {tab === 'eval' && <EvalView />}
    </div>
  )
}
