"""A proxy in front of SGLang that applies a LoRA adapter to requests that select none.

SGLang applies an adapter only to a request that names it, in ``lora_path`` or as
``<served_model_name>:<adapter>`` in ``model``. A client that can't, such as an
eval's runner that sends its own model name, reaches the adapter through this
proxy. Standard library only: it runs in whatever image serves the model.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Headers that describe one hop's connection, not the request, so they aren't forwarded.
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-length",
    "host",
}


def with_adapter(body: bytes, adapter: str) -> bytes:
    """``body`` with ``lora_path`` set to ``adapter``, unless it isn't a JSON object or already selects an adapter."""
    try:
        payload = json.loads(body)
    except ValueError:
        return body
    if not isinstance(payload, dict):
        return body
    if payload.get("lora_path") or ":" in str(payload.get("model") or ""):
        return body
    return json.dumps({**payload, "lora_path": adapter}).encode()


def serve(port: int, upstream_port: int, adapter: str) -> ThreadingHTTPServer:
    """Listen on ``port`` in a background thread, forwarding to SGLang on ``upstream_port``."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def forward(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            if body:
                body = with_adapter(body, adapter)
            headers = {
                k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS
            }
            if body:
                headers["Content-Length"] = str(len(body))
            upstream = http.client.HTTPConnection("127.0.0.1", upstream_port)
            try:
                upstream.request(
                    self.command, self.path, body=body or None, headers=headers
                )
                response = upstream.getresponse()
                self.send_response(response.status)
                for key, value in response.getheaders():
                    if key.lower() not in _HOP_HEADERS:
                        self.send_header(key, value)
                if response.status in (204, 304):
                    self.end_headers()
                    return
                # Chunked, so streamed completions reach the client as SGLang writes them.
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while chunk := response.read1(65536):
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            finally:
                upstream.close()

        do_GET = do_POST = do_PUT = do_DELETE = forward

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
