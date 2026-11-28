// A simple two-tone alarm made with the Web Audio API (no sound file needed).
let ctx = null

// Browsers only allow audio after a user click, so call this from a button handler.
export function unlockAudio() {
  if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)()
  if (ctx.state === 'suspended') ctx.resume()
}

export function playAlarm(seconds = 3) {
  unlockAudio()
  const start = ctx.currentTime
  const beep = 0.25 // seconds per tone
  for (let i = 0; i * beep < seconds; i++) {
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'square'
    osc.frequency.value = i % 2 === 0 ? 880 : 660
    gain.gain.value = 0.15
    osc.connect(gain).connect(ctx.destination)
    osc.start(start + i * beep)
    osc.stop(start + (i + 1) * beep - 0.02)
  }
}
