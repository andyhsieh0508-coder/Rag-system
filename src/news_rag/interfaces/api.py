from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from news_rag.bootstrap import AppContainer


INDEX_HTML = """<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>新聞 RAG 測試</title>
  <style>
    :root { color-scheme: light; font-family: system-ui, "Noto Sans TC", sans-serif; }
    body { margin: 0; background: #f5f7fb; color: #172033; }
    main { max-width: 900px; margin: 48px auto; padding: 0 20px; }
    .card { background: white; border-radius: 16px; padding: 24px; box-shadow: 0 10px 30px #17203314; }
    h1 { margin-top: 0; }
    textarea { width: 100%; min-height: 110px; box-sizing: border-box; padding: 14px;
      border: 1px solid #cad2e1; border-radius: 10px; font: inherit; resize: vertical; }
    button { margin-top: 12px; border: 0; border-radius: 10px; padding: 11px 18px;
      background: #2457d6; color: white; font: inherit; cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
    #status { margin: 18px 0 8px; color: #536079; }
    #answer { white-space: pre-wrap; line-height: 1.75; }
    .source { margin-top: 12px; padding: 12px; background: #f1f4fa; border-radius: 10px; }
    .meta { color: #68748b; font-size: .9rem; }
  </style>
</head>
<body>
  <main>
    <div class="card">
      <h1>新聞 RAG 測試</h1>
      <p>目前索引包含本機 1,090 篇新聞。輸入問題後，系統會檢索新聞並交給本機 LLM 回答。</p>
      <form id="ask-form">
        <textarea id="question" required maxlength="2000"
          placeholder="例如：聯電最近有哪些重要新聞？"></textarea>
        <button id="submit" type="submit">開始查詢</button>
      </form>
      <div id="status"></div>
      <div id="answer"></div>
      <div id="sources"></div>
    </div>
  </main>
  <script>
    const form = document.getElementById("ask-form");
    const question = document.getElementById("question");
    const submit = document.getElementById("submit");
    const status = document.getElementById("status");
    const answer = document.getElementById("answer");
    const sources = document.getElementById("sources");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      submit.disabled = true;
      status.textContent = "正在檢索新聞並產生回答…";
      answer.textContent = "";
      sources.replaceChildren();
      try {
        const response = await fetch("/v1/ask", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({question: question.value})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || data.error || "查詢失敗");
        status.textContent =
          `狀態：${data.evidence_status}｜耗時：${data.latency_ms} ms｜${data.request_id}`;
        answer.textContent = data.answer;
        for (const citation of data.citations || []) {
          const item = document.createElement("div");
          item.className = "source";
          const title = document.createElement("strong");
          title.textContent = citation.title;
          const meta = document.createElement("div");
          meta.className = "meta";
          meta.textContent = [citation.source, citation.published_at].filter(Boolean).join("｜");
          item.append(title, meta);
          sources.append(item);
        }
      } catch (error) {
        status.textContent = "錯誤";
        answer.textContent = error.message;
      } finally {
        submit.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


def serve(container: AppContainer, host: str = "127.0.0.1", port: int = 8080) -> None:
    handler = _build_handler(container)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"News RAG API listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _build_handler(container: AppContainer):
    class RequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/index.html"}:
                self._html(HTTPStatus.OK, INDEX_HTML)
                return
            if self.path == "/health/live":
                self._json(HTTPStatus.OK, {"status": "live"})
                return
            if self.path == "/health/ready":
                self._json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "articles": container.store.count_articles(),
                        "chunks": container.store.count_chunks(),
                    },
                )
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/ask":
                self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("invalid request body length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                question = str(payload.get("question", ""))
                result = container.ask_questions.ask(
                    question, request_id=payload.get("request_id")
                )
                self._json(HTTPStatus.OK, result.to_dict())
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # Keep service boundary from leaking tracebacks.
                self._json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "internal_error", "detail": str(exc)},
                )

        def log_message(self, format: str, *args) -> None:
            print(f"{self.address_string()} - {format % args}")

        def _json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self, status: HTTPStatus, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return RequestHandler


def create_fastapi_app(container: AppContainer | None = None):
    """Optional FastAPI adapter; the standard-library server remains the fallback."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel
    except ImportError as exc:
        raise RuntimeError("install the 'api' extra to use FastAPI") from exc

    container = container or AppContainer.build()
    app = FastAPI(title="News RAG Agent", version="0.1.0")

    class AskRequest(BaseModel):
        question: str
        request_id: str | None = None

    @app.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    @app.get("/health/live")
    def live():
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        return {
            "status": "ready",
            "articles": container.store.count_articles(),
            "chunks": container.store.count_chunks(),
        }

    @app.post("/v1/ask")
    def ask(request: AskRequest):
        try:
            return container.ask_questions.ask(
                request.question, request.request_id
            ).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app

