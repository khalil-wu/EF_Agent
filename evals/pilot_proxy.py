"""Local, audited API relay for generation-setting-matched development pilots."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def serve(root: Path, port: int, *, upstream_url: str, model: str, pace_seconds: float, max_requests: int = 12, enable_thinking: bool | None = False) -> None:
    key = os.environ["EEGAGENT_LLM_API_KEY"]
    counts: dict[str, int] = {}
    lock = threading.Lock()
    pace_lock = threading.Lock()
    next_request = [0.0]
    root.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            run_id = self.path.strip("/").split("/")[0]
            if not run_id.replace("-", "").replace("_", "").isalnum():
                self.send_error(400)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                counts[run_id] = counts.get(run_id, 0) + 1
                number = counts[run_id]
            if max_requests > 0 and number > max_requests:
                self.send_error(400, "Pilot model-call budget exhausted")
                return
            body.update(model=model, temperature=0.2, max_tokens=8192)
            if enable_thinking is not None:
                body["enable_thinking"] = enable_thinking
            directory = root / run_id
            directory.mkdir(exist_ok=True)
            (directory / f"{number:02d}.request.json").write_text(
                json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
            request = urllib.request.Request(
                upstream_url,
                data=json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            waiting = time.monotonic()
            with pace_lock:
                time.sleep(max(0, next_request[0] - time.monotonic()))
                next_request[0] = time.monotonic() + pace_seconds
            admission_wait = time.monotonic() - waiting
            started = time.monotonic()
            response_log = directory / f"{number:02d}.response"
            status = 502
            try:
                with urllib.request.urlopen(request, timeout=150) as response:
                    status = response.status
                    self.send_response(status)
                    self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    with response_log.open("wb") as output:
                        if body.get("stream"):
                            for line in response:
                                output.write(line)
                                self.wfile.write(line)
                                self.wfile.flush()
                        else:
                            content = response.read()
                            output.write(content)
                            self.wfile.write(content)
            except urllib.error.HTTPError as error:
                status = error.code
                if status == 429:
                    with pace_lock:
                        next_request[0] = max(next_request[0], time.monotonic() + 65)
                content = error.read()
                response_log.write_bytes(content)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except (OSError, TimeoutError) as error:
                response_log.with_suffix(".error.txt").write_text(str(error), encoding="utf-8")
                self.close_connection = True
            finally:
                (directory / f"{number:02d}.meta.json").write_text(json.dumps({
                    "http_status": status, "seconds": round(time.monotonic() - started, 3),
                    "admission_wait_seconds": round(admission_wait, 3),
                    "stream": body.get("stream", False), "enable_thinking": enable_thinking,
                    "temperature": 0.2, "max_tokens": 8192,
                    "model": model, "upstream_url": upstream_url,
                }, indent=2), encoding="utf-8")

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18200)
    parser.add_argument("--upstream-url", default=os.environ.get("PILOT_UPSTREAM_URL", "https://api.siliconflow.cn/v1/chat/completions"))
    parser.add_argument("--model", default=os.environ.get("PILOT_MODEL", "Qwen/Qwen3.5-35B-A3B"))
    parser.add_argument("--pace-seconds", type=float, default=float(os.environ.get("PILOT_PACE_SECONDS", "32")))
    parser.add_argument("--max-requests", type=int, default=int(os.environ.get("PILOT_MAX_REQUESTS", "12")))
    parser.add_argument("--enable-thinking", action="store_true", default=os.environ.get("PILOT_ENABLE_THINKING", "").lower() in ("1", "true", "yes"))
    args = parser.parse_args()
    thinking_env = os.environ.get("PILOT_ENABLE_THINKING", "").strip().lower()
    enable_thinking: bool | None = None if thinking_env in ("auto", "omit", "none") else args.enable_thinking
    serve(args.root, args.port, upstream_url=args.upstream_url, model=args.model, pace_seconds=args.pace_seconds, max_requests=args.max_requests, enable_thinking=enable_thinking)
