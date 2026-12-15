# Enterprise AI Workspace

React + TypeScript client for the existing local FastAPI service. Node.js 22.12+ (use a supported Node LTS version).

1. Start the backend (Docker Compose overlay or local Uvicorn) on `127.0.0.1:8000`.
2. From `frontend/`: `npm install`, `npm test`, `npm run build`, `npm run dev`.
3. Open `http://127.0.0.1:5173` and enter the actual API key. Never commit a key or put it in a VITE_ variable.

The local Vite proxy forwards `/health` and `/v1` to the API without changing backend CORS. No key is written to localStorage, sessionStorage, or disk by the client. It is held in browser memory until disconnect or refresh. Do not expose the dev server to a network. Production serving and frontend CI are separate next steps.

Chat messages are a local display history only; `/v1/query` is stateless. The API exposes individual approval threads, not a listing endpoint. The approval screen displays threads seen in the current UI session and accepts previously saved thread IDs. Decisions require an explicit review checkbox and a separate click; the server remains the authority. On a network error, inspect the same thread before attempting another decision; writes are never automatically retried. Metrics are snapshots of the current process, not durable telemetry. The Docker API uses its own tasks database.
