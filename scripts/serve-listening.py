"""Serve the local listening page and its native speaker controls."""

import argparse
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import subprocess
from threading import Lock
from urllib.parse import unquote, urlsplit
import wave


DEFAULT_PAGE = Path(__file__).resolve().parents[1] / 'results/persian-phase2/evaluation-multilingual/index.html'
PLAYER_SCRIPT = Path(__file__).with_name('listening-player.js')
RANGE = re.compile(r'bytes=(\d{0,20})-(\d{0,20})')


class SampleList(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        source = dict(attrs).get('src')
        if tag == 'audio' and source:
            self.sources.append(source)


def load_page(path):
    text = path.read_text(encoding='utf-8')
    parser = SampleList()
    parser.feed(text)
    samples = {}
    for name in parser.sources:
        clip = (path.parent / name).resolve()
        if not clip.is_relative_to(path.parent) or clip.suffix != '.wav':
            raise ValueError(f'not a local listening sample: {name}')
        with wave.open(str(clip)) as wav:
            samples[name] = (clip, wav.getnframes() / wav.getframerate())
    if not samples or '</body>' not in text:
        raise ValueError('the listening page needs audio samples and a closing body tag')
    text = text.replace('</body>', '<script src="/listening-player.js" defer></script>\n</body>')
    return text.encode(), samples


def byte_range(header, length):
    match = RANGE.fullmatch(header or '')
    if not match or not any(match.groups()):
        return None
    if not match[1]:
        if int(match[2]) == 0:
            raise ValueError('empty suffix range')
        return max(0, length - int(match[2])), length - 1
    start = int(match[1])
    end = min(int(match[2]), length - 1) if match[2] else length - 1
    if end < start:
        raise ValueError('range outside file')
    return start, end


class Speaker:
    def __init__(self):
        self.job = None
        self.lock = Lock()

    def _stop(self):
        if self.job is not None and self.job.poll() is None:
            self.job.terminate()
            try:
                self.job.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.job.kill()
                self.job.wait()
        self.job = None

    def stop(self):
        with self.lock:
            self._stop()

    def play(self, path):
        with self.lock:
            self._stop()
            self.job = subprocess.Popen(['pw-play', str(path)],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            try:
                code = self.job.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                return
            if code:
                raise OSError('system output player did not start')


def handler_for(address, page, samples, speaker):
    class ListeningHandler(BaseHTTPRequestHandler):
        def _headers(self, status, content_type, length, **headers):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(length))
            self.send_header('Cache-Control', 'no-store')
            for name, value in headers.items():
                self.send_header(name.replace('_', '-'), value)
            self.end_headers()

        def _body(self, status, content_type, data):
            self._headers(status, content_type, len(data))
            if self.command != 'HEAD':
                self.wfile.write(data)

        def _json(self, status, value):
            self._body(status, 'application/json', json.dumps(value).encode())

        def _audio(self, clip):
            with clip.open('rb') as stream:
                length = clip.stat().st_size
                try:
                    selection = byte_range(self.headers.get('Range'), length)
                except ValueError:
                    self._headers(416, 'audio/wav', 0, Accept_Ranges='bytes', Content_Range=f'bytes */{length}')
                    return
                start, end = selection or (0, length - 1)
                remaining = end - start + 1
                headers = {'Accept_Ranges': 'bytes'}
                if selection:
                    headers['Content_Range'] = f'bytes {start}-{end}/{length}'
                self._headers(206 if selection else 200, 'audio/wav', remaining, **headers)
                if self.command == 'HEAD':
                    return
                stream.seek(start)
                try:
                    while remaining:
                        chunk = stream.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_GET(self):
            if self.headers.get('Host') != address:
                self._json(403, {'error': 'local_page_required'})
                return
            path = unquote(urlsplit(self.path).path)
            if path in ('/', '/index.html'):
                self._body(200, 'text/html; charset=utf-8', page)
            elif path == '/listening-player.js':
                self._body(200, 'text/javascript; charset=utf-8', PLAYER_SCRIPT.read_bytes())
            elif path[1:] in samples:
                self._audio(samples[path[1:]][0])
            else:
                self._json(404, {'error': 'sample_not_found'})

        do_HEAD = do_GET

        def do_POST(self):
            if self.headers.get('Host') != address or self.headers.get('Origin') != f'http://{address}':
                self._json(403, {'error': 'local_page_required'})
                return
            if self.path not in ('/local-playback', '/local-playback/stop'):
                self._json(404, {'error': 'route_not_found'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 512 or self.headers.get_content_type() != 'application/json':
                    raise ValueError
                value = json.loads(self.rfile.read(size))
                if not isinstance(value, dict):
                    raise ValueError
            except (ValueError, UnicodeError):
                self._json(400, {'error': 'invalid_request'})
                return
            if self.path.endswith('/stop'):
                speaker.stop()
                self._json(200, {'playing': False})
                return
            name = value.get('sample')
            if not isinstance(name, str) or name not in samples:
                self._json(404, {'error': 'sample_not_found'})
                return
            path, seconds = samples[name]
            try:
                speaker.play(path)
            except OSError:
                self._json(503, {'error': 'speaker_unavailable'})
                return
            self._json(200, {'playing': True, 'seconds': seconds})

    return ListeningHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8838)
    parser.add_argument('--page', type=Path, default=DEFAULT_PAGE)
    args = parser.parse_args()
    page, samples = load_page(args.page.resolve())
    speaker = Speaker()
    handler = handler_for(f'127.0.0.1:{args.port}', page, samples, speaker)

    def shutdown(_signal, _frame):
        raise SystemExit

    signal.signal(signal.SIGTERM, shutdown)
    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
            server.serve_forever()
    finally:
        speaker.stop()


if __name__ == '__main__':
    main()
