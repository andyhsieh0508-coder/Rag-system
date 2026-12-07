from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from news_rag.bootstrap import AppContainer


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

    return RequestHandler


def create_fastapi_app(container: AppContainer | None = None):
    """Optional FastAPI adapter; the standard-library server remains the fallback."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as exc:
        raise RuntimeError("install the 'api' extra to use FastAPI") from exc

    container = container or AppContainer.build()
    app = FastAPI(title="News RAG Agent", version="0.1.0")

    class AskRequest(BaseModel):
        question: str
        request_id: str | None = None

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

