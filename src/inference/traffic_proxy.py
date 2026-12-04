#!/usr/bin/env python3
"""Lightweight HTTP reverse proxy that logs API traffic to traffic.jsonl.

Started inside the container by batch_run.sh when --traffic is enabled.
Listens on localhost:8080, forwards to the original API baseURL.
opencode.json is patched to point baseURL at http://localhost:8080/v1.

Usage:
    python3 traffic_proxy.py --target https://api.example.com/v1 --log /workspace/traffic.jsonl
"""

import argparse
import json
import ssl
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


class ProxyHandler(BaseHTTPRequestHandler):
    target: str
    log_path: str

    def _proxy(self):
        start = time.time()

        content_len = int(self.headers.get("Content-Length", 0))
        req_body = self.rfile.read(content_len) if content_len else b""

        # Strip /v1 prefix since target already includes it
        path = self.path
        if path.startswith("/v1"):
            path = path[3:]
        url = self.target.rstrip("/") + path

        # Forward headers (skip hop-by-hop)
        skip = {"host", "transfer-encoding", "connection"}
        headers = {k: v for k, v in self.headers.items() if k.lower() not in skip}

        req = Request(url, data=req_body or None, headers=headers, method=self.command)

        # Allow HTTPS upstream
        ctx = ssl.create_default_context()

        try:
            resp = urlopen(req, timeout=300, context=ctx)
            status = resp.status
            resp_body = resp.read()
            resp_headers = dict(resp.getheaders())
        except HTTPError as e:
            status = e.code
            resp_body = e.read()
            resp_headers = dict(e.headers.items())
        except URLError as e:
            self.send_error(502, str(e.reason))
            return

        latency = time.time() - start

        self.send_response(status)
        skip_resp = {"transfer-encoding", "connection", "content-encoding", "content-length"}
        for k, v in resp_headers.items():
            if k.lower() not in skip_resp:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        self.wfile.write(resp_body)

        entry = {
            "ts": round(start, 3),
            "method": self.command,
            "path": self.path,
            "status": status,
            "req_bytes": len(req_body),
            "resp_bytes": len(resp_body),
            "latency_ms": round(latency * 1000, 1),
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def do_POST(self):
        self._proxy()

    def do_GET(self):
        self._proxy()

    def do_PUT(self):
        self._proxy()

    def do_DELETE(self):
        self._proxy()

    def do_PATCH(self):
        self._proxy()

    def log_message(self, format, *args):
        pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except ConnectionResetError:
            pass

    def handle(self):
        try:
            super().handle()
        except ConnectionResetError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Target API base URL")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log", default="/workspace/traffic.jsonl")
    args = parser.parse_args()

    ProxyHandler.target = args.target
    ProxyHandler.log_path = args.log

    server = HTTPServer(("127.0.0.1", args.port), ProxyHandler)
    server.handle_error = lambda request, client_address: None  # suppress tracebacks
    print(f"Traffic proxy: 127.0.0.1:{args.port} -> {args.target}", flush=True)
    print(f"Logging to: {args.log}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
