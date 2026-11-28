import { useEffect, useState } from 'react'
import { API_URL } from './api.js'

// Evaluation dashboard: reads results/metrics.json through GET /metrics.
export default function EvalView() {
  const [metrics, setMetrics] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch(`${API_URL}/metrics`)
      .then(async (r) => {
        const data = await r.json()
        if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`)
        setMetrics(data)
      })
      .catch((e) => setError(e.message))
  }, [])

  const pct = (x) => (x === null || x === undefined ? 'n/a' : `${(x * 100).toFixed(1)}%`)

  if (error) return <main><p className="error">Could not load metrics: {error}</p></main>
  if (!metrics) return <main><p>Loading metrics...</p></main>

  return (
    <main className="eval">
      <p className="small">
        {metrics.dataset} - stage {metrics.stage} model - generated {metrics.generated_at}
      </p>

      <section className="cards">
        <div className="card">
          <div className="card-label">Overall accuracy</div>
          <div className="card-value">{pct(metrics.overall_accuracy)}</div>
          <div className="small">chance level {pct(metrics.chance_accuracy)}</div>
        </div>
        <div className="card">
          <div className="card-label">Seen speakers</div>
          <div className="card-value">{pct(metrics.seen_speakers.accuracy)}</div>
          <div className="small">{metrics.seen_speakers.n_clips} clips</div>
        </div>
        <div className="card">
          <div className="card-label">Unseen speakers</div>
          <div className="card-value">{pct(metrics.unseen_speakers.accuracy)}</div>
          <div className="small">{metrics.unseen_speakers.n_clips} clips</div>
        </div>
      </section>

      <section className="eval-grid">
        <div className="panel">
          <h2>Confusion matrix</h2>
          <img className="cm" alt="Confusion matrix of true versus predicted phrases"
            src={`${API_URL}/results/${metrics.confusion_matrix_png}?t=${encodeURIComponent(metrics.generated_at)}`} />
        </div>
        <div className="panel">
          <h2>Per-class accuracy</h2>
          <table>
            <thead><tr><th>Phrase</th><th>Accuracy</th></tr></thead>
            <tbody>
              {Object.entries(metrics.per_class_accuracy).map(([name, acc]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>
                    <div className="mini-bar"><div style={{ width: `${(acc || 0) * 100}%` }} /></div>
                    {pct(acc)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  )
}
