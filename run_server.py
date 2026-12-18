from __future__ import annotations

import socket
import threading
import time
import webbrowser

import uvicorn


def find_free_port(start_port: int = 8000, end_port: int = 8100) -> int:
    for port in range(start_port, end_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def open_browser_later(url: str) -> None:
    time.sleep(1.5)
    webbrowser.open(url)


if __name__ == "__main__":
    port = find_free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"Freier Port gefunden: {port}")
    print(f"Starte Diebstahlueberwachung auf {url} ...")
    threading.Thread(target=open_browser_later, args=(url,), daemon=True).start()
    uvicorn.run("app.main:app", host="127.0.0.1", port=port)
