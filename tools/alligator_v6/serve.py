"""Four hour review of the four comparison files on a private IPv4 address."""

import ipaddress
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from threading import Timer

root = Path("phone").resolve()
allowed = {
    "index.html": "text/html; charset=utf-8",
    "comparison.png": "image/png",
    "shapes.bin": "application/octet-stream",
    "viewer.js": "application/javascript",
}
ip = ipaddress.IPv4Address(sys.argv[1])
if not ip.is_private or ip.is_unspecified:
    raise SystemExit("Choose a local IP.")
subnet = ipaddress.ip_network(f"{ip}/24", strict=False)
port = 5265


class Local(ThreadingHTTPServer):
    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if (
            self.headers.get("Host") != f"{ip}:{port}"
            or ipaddress.ip_address(self.client_address[0]) not in subnet
        ):
            return self.send_error(403)
        name = self.path.partition("?")[0][1:] or "index.html"
        if name not in allowed:
            return self.send_error(404)
        zipped = (
            "gzip" in self.headers.get("Accept-Encoding", "")
            and name != "comparison.png"
        )
        src = root / (name + ".gz" if zipped else name)
        if not src.is_file() or src.is_symlink():
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", allowed[name])
        self.send_header("Content-Length", str(src.stat().st_size))
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src data:; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.send_header("Vary", "Accept-Encoding")
        if zipped:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(src.read_bytes())
        return None

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


with Local((str(ip), port), Handler) as server:
    print(f"http://{ip}:{port}/", flush=True)
    timer = Timer(14400, server.shutdown)
    timer.daemon = True
    timer.start()
    server.serve_forever()
