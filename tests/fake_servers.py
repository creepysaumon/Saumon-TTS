"""Faux serveurs locaux pour tester Kick (websocket Centrifugo) et YouTube (HTTP)."""

import base64
import hashlib
import json
import queue
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class FakeCentrifugoServer:
    """Serveur websocket minimal qui imite Centrifugo (protocole JSON), utilisé par le chat Kick."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        self.url = f"ws://127.0.0.1:{self.port}/connection/websocket"
        self.received: "queue.Queue[dict]" = queue.Queue()
        self.connections: list[socket.socket] = []
        self.connected = threading.Event()
        self._closed = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._closed:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(4096)
            if not chunk:
                return
            data += chunk
        key = ""
        for line in data.decode().split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
        accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode()).digest()).decode()
        conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n").encode())
        self.connections.append(conn)
        self.connected.set()
        while True:
            try:
                frame = self._read_frame(conn)
            except OSError:
                return
            if frame is None:
                return
            msg = json.loads(frame)
            self.received.put(msg)
            if "connect" in msg:
                self.send_raw(json.dumps({"id": msg["id"], "connect": {"client": "c1", "ping": 25}}))
            elif "subscribe" in msg:
                self.send_raw(json.dumps({"id": msg["id"], "subscribe": {}}))

    @staticmethod
    def _recv_exact(conn, n):
        buf = b""
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise OSError("fermé")
            buf += chunk
        return buf

    def _read_frame(self, conn):
        b1, b2 = self._recv_exact(conn, 2)
        opcode = b1 & 0x0F
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._recv_exact(conn, 2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._recv_exact(conn, 8))[0]
        mask = self._recv_exact(conn, 4) if b2 & 0x80 else b"\0\0\0\0"
        payload = bytes(c ^ mask[i % 4] for i, c in enumerate(self._recv_exact(conn, length)))
        if opcode == 0x8:
            return None
        if opcode == 0x9:  # ping -> pong
            return self._read_frame(conn)
        return payload.decode()

    def send_raw(self, text: str, conn_index: int = -1):
        data = text.encode()
        header = bytes([0x81])
        if len(data) < 126:
            header += bytes([len(data)])
        elif len(data) < 65536:
            header += bytes([126]) + struct.pack(">H", len(data))
        else:
            header += bytes([127]) + struct.pack(">Q", len(data))
        self.connections[conn_index].sendall(header + data)

    def publish(self, channel: str, data, conn_index: int = -1):
        self.send_raw(json.dumps({"push": {"channel": channel, "pub": {"data": data}}}), conn_index)

    def send_event(self, channel: str, event: str, data, conn_index: int = -1):
        """Événement façon Kick : {"event": ..., "data": "<json en texte>"}."""
        self.publish(channel, {"event": event, "data": json.dumps(data)}, conn_index)

    def expect(self, kind: str, timeout: float = 5) -> dict:
        """Attend une commande du client : "connect", "subscribe" ou "pong" (trame vide)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                msg = self.received.get(timeout=0.1)
            except queue.Empty:
                continue
            if (kind == "pong" and msg == {}) or kind in msg:
                return msg
        raise AssertionError(f"pas reçu de commande {kind!r}")

    def drop_all(self):
        for c in self.connections:
            try:
                c.shutdown(socket.SHUT_RDWR)
                c.close()
            except OSError:
                pass

    def close(self):
        self._closed = True
        self.drop_all()
        self.sock.close()


class FakeHttpServer:
    """Serveur HTTP local : routes[(méthode, chemin)] = fonction(corps json|None, query) -> (code, texte)."""

    def __init__(self):
        self.routes: dict = {}
        self.requests: list[tuple[str, str, dict | None]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _handle(self, method):
                path, _, query = self.path.partition("?")
                body = None
                if method == "POST":
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                outer.requests.append((method, self.path, body))
                fn = outer.routes.get((method, path))
                code, text = fn(body, query) if fn else (404, "not found")
                data = text.encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
