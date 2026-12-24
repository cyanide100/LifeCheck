"""Dependency-free server (standard library only). Run: python simple_server.py  -> http://127.0.0.1:8000"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import core

PAGE = (Path(__file__).parent / "static" / "index.html").read_bytes()


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send(200, json.dumps(core.predict(data)).encode(), "application/json")
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")


if __name__ == "__main__":
    print("LifeCheck running at http://127.0.0.1:8000")
    HTTPServer(("127.0.0.1", 8000), H).serve_forever()
