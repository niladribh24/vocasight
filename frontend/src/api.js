// Contract: docs/api.md
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export async function transcribeClip(blob, history = []) {
  const form = new FormData();
  const ext = blob.type.includes("mp4") ? "mp4" : "webm";
  form.append("video", blob, `clip.${ext}`);
  form.append("history", JSON.stringify(history));

  const res = await fetch(`${API_BASE_URL}/transcribe`, { method: "POST", body: form });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(data?.error?.message || `Request failed (${res.status})`);
  }
  return data; // { raw, corrected, time_taken }
}
