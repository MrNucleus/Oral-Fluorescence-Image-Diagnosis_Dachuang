"""Read-only loopback preview of the latest Joint5 dashboard. No data directory listing."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]/'reports/joint5'

class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ('/','/index.html'):
            self.send_error(404)
            return
        paths=sorted(ROOT.glob('*/index.html'))
        if not paths:
            self.send_error(404,'No training dashboard')
            return
        body=paths[-1].read_bytes()
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self,*args):
        pass

if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',13952),Dashboard) as server:
        print('http://127.0.0.1:13952/',flush=True)
        server.serve_forever()
