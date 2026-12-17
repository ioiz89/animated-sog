"""Starts the render server when a viewer asks for it: the server page POSTs /render/wake when its WebSocket finds no
server, and this starts server.py (which loads the take on the GPU in about a minute, and exits by itself after
--idle-exit minutes without a viewer). Holds no GPU memory itself, so it can run all the time.

    python wake.py -- <server.py and its arguments>
    POST /render/wake  ->  {"state": "running"}   the server answers on its port
                           {"state": "starting"}  it is loading (started now, or earlier)
"""
import argparse, json, logging, socket, subprocess, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8801)
ap.add_argument("--server-port", type=int, default=8800, help="the render server's port")
ap.add_argument("--log", default="server_wake.log", help="the render server's output")
ap.add_argument("command", nargs="+", help="the render server: server.py and its arguments")
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("wake")
proc = None


def answering():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", a.server_port)) == 0


def wake():
    global proc
    if answering():
        return "running"
    if proc is None or proc.poll() is not None:
        # a server started some other way (render_server_start.bat) is still loading: it will answer soon
        if subprocess.run(["pgrep", "-f", "python server.py"], capture_output=True).returncode == 0:
            return "starting"
        log.info("a viewer is waiting: starting the render server")
        out = open(Path(a.log), "a")
        proc = subprocess.Popen([sys.executable, *a.command], stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    return "starting"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.dumps({"state": wake()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


log.info(f"listening on 127.0.0.1:{a.port}; starts: {' '.join(a.command)}")
ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
