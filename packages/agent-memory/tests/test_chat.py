import http.server
import json
import threading

import pytest

from agent_memory import chat
from agent_memory.chat import ChatClient
from agent_memory.model import ServiceError

REPLY = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3}}


def _serve(responses):
    """A local server that answers each POST with the next of ``responses``: an HTTP status, or "drop" to close the
    connection without a reply."""
    pending = list(responses)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            action = pending.pop(0)
            if action == "drop":
                self.close_connection = True
                self.connection.shutdown(2)
                return
            body = json.dumps(REPLY if action == 200 else {"error": "busy"}).encode()
            self.send_response(action)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            """Keep request lines out of the test output."""

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, pending


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(chat.time, "sleep", lambda seconds: None)


def _client(server, retries=3):
    return ChatClient(f"http://127.0.0.1:{server.server_port}", "m", max_retries=retries, timeout=5)


@pytest.mark.parametrize("failure", [429, 503, "drop"])
def test_a_passing_failure_is_retried(failure):
    server, pending = _serve([failure, failure, 200])
    replies = _client(server).complete([{"role": "user", "content": "hi"}], max_tokens=5, temperature=0.0)
    assert replies[0].text == "ok" and pending == []
    server.shutdown()


def test_retries_run_out_with_a_service_error():
    server, _ = _serve([429, 429, 429])
    with pytest.raises(ServiceError):
        _client(server, retries=2).complete([{"role": "user", "content": "hi"}], max_tokens=5, temperature=0.0)
    server.shutdown()


def test_a_refusal_is_not_retried():
    server, pending = _serve([401, 200])
    with pytest.raises(ServiceError):
        _client(server).complete([{"role": "user", "content": "hi"}], max_tokens=5, temperature=0.0)
    assert pending == [200]
    server.shutdown()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
