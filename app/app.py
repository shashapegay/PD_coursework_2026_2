"""Local web demo for the LitSearch search engine."""

import argparse
import json
import sys
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


PAGE = Path(__file__).with_name("search.html")
MAX_QUERY_LENGTH = 500
ALLOWED_LIMITS = (5, 10, 20)


class SearchHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, index, methods, page):
        self.index = index
        self.methods = methods
        self.page = page
        super().__init__(*args)

    def _respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._respond(status, "application/json; charset=utf-8", body)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self._respond(200, "text/html; charset=utf-8", self.page)
        elif url.path == "/api/search":
            self._search(parse_qs(url.query, keep_blank_values=True))
        else:
            self.send_error(404)

    def _search(self, params):
        query = params.get("q", [""])[0].strip()
        method = params.get("method", ["Гибрид"])[0]
        try:
            limit = int(params.get("limit", ["5"])[0])
        except ValueError:
            limit = 0
        if not 1 <= len(query) <= MAX_QUERY_LENGTH:
            self._json(400, {"error": "Введите запрос длиной от 1 до 500 символов."})
        elif method not in self.methods or limit not in ALLOWED_LIMITS:
            self._json(400, {"error": "Выберите метод поиска и число результатов."})
        else:
            self._json(200, {"hits": self.index.search(query, limit, method)})


def main():
    parser = argparse.ArgumentParser(description="Локальный интерфейс поиска по LitSearch")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервера")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Порт должен быть в диапазоне от 0 до 65535.")

    try:
        from search_engine import METHODS, SearchIndex, load_litsearch
    except ModuleNotFoundError as e:
        if e.name != "numpy":
            raise
        sys.exit("Установите NumPy командой: python -m pip install numpy")

    print("Строится поисковый индекс LitSearch…", flush=True)
    try:
        docs, _, _ = load_litsearch()
        index = SearchIndex(docs)
        handler = partial(SearchHandler, index=index, methods=METHODS, page=PAGE.read_bytes())
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"Откройте http://127.0.0.1:{server.server_port} · остановка Ctrl+C", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as e:
        sys.exit(f"Ошибка запуска: {e}")


if __name__ == "__main__":
    main()
