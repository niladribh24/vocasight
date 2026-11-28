// Where the FastAPI backend runs. Override with VITE_API_URL=http://host:port
// "localhost" is replaced by 127.0.0.1: on Windows, "localhost" tries IPv6 (::1) first and
// uvicorn only listens on IPv4, which adds a ~2 s delay to every request.
const host = window.location.hostname === 'localhost' ? '127.0.0.1' : window.location.hostname
export const API_URL = import.meta.env.VITE_API_URL || `http://${host}:8000`
export const WS_URL = API_URL.replace(/^http/, 'ws') + '/ws'
