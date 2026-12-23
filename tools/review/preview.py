"""Serve only the motion study and its movies on the selected local IPv4 interface."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import re
import sys
from pathlib import Path
from threading import Timer

ROOT = Path(__file__).resolve().parents[2] / "species/tyrannosaurus-rex/reviews"
VERSION = "v3" if "--v3" in sys.argv else "v2"
ROOT = ROOT / f"lips-{VERSION}"
TYPES = {
    "index.html": "text/html; charset=utf-8",
    "style.css": "text/css",
    "viewer.js": "text/javascript",
    **{f"{k}.mp4": "video/mp4" for k in ("walk", "idle", "open")},
}
PORT = 5258 if VERSION == "v3" else 5257


class Review(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.send_file(False)

    def do_GET(self):
        self.send_file(True)

    def send_file(self, body):
        name = self.path.partition("?")[0][1:] or "index.html"
        if (
            ipaddress.ip_address(self.client_address[0]) not in network
            or self.headers.get("Host") != f"{ip}:{PORT}"
        ):
            self.send_error(403)
            return
        if name not in TYPES or not (ROOT / name).is_file():
            self.send_error(404)
            return
        with (ROOT / name).open("rb") as f:
            size = f.seek(0, 2)
            start, end = 0, size - 1
            # Mobile Safari probes the media with a short byte range before playback.
            part = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if part:
                start = int(part[1])
                end = min(end, int(part[2] or end))
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if part else 200)
            self.send_header("Content-Type", TYPES[name])
            self.send_header("Accept-Ranges", "bytes")
            self.send_header(
                "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"
            )
            if part:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            remaining = end - start + 1
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            if not body:
                return
            f.seek(start)
            try:
                while remaining:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ip = ipaddress.IPv4Address(sys.argv[1])
    if not ip.is_private or ip.is_unspecified:
        raise SystemExit("Choose a private IPv4 interface.")
    network = ipaddress.ip_network(f"{ip}/24", strict=False)
    with ThreadingHTTPServer((str(ip), PORT), Review) as server:
        print(f"http://{ip}:{PORT}/", flush=True)
        timer = Timer(4 * 3600, server.shutdown)
        timer.daemon = True
        timer.start()
        server.serve_forever()
