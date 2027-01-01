"""Run the browser demo: python start.py"""
import functools, http.server, os, threading, webbrowser
H = http.server.SimpleHTTPRequestHandler
H.extensions_map = {**H.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json"}
port = int(os.environ.get("PORT", 8080)); url = f"http://127.0.0.1:{port}"
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=os.path.dirname(os.path.abspath(__file__))))
print("Demo:", url, "(band karne ke liye Ctrl+C)"); threading.Timer(1, webbrowser.open, [url]).start()
try: srv.serve_forever()
except KeyboardInterrupt: pass
