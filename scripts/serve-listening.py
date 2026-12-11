"""Serve the local listening page and its native speaker controls."""

import argparse
from html import escape
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Lock
from urllib.parse import quote, unquote, urlsplit
import wave


DEFAULT_PAGE = Path(__file__).resolve().parents[1] / 'results/persian-phase2/evaluation-multilingual/index.html'
BENCHMARK_AUDIO = DEFAULT_PAGE.parents[2] / 'audio'
PUBLISHED_BENCHMARK_AUDIO = BENCHMARK_AUDIO.parent / 'benchmark/audio'
PLAYER_SCRIPT = Path(__file__).with_name('listening-player.js')
RANGE = re.compile(r'bytes=(\d{0,20})-(\d{0,20})')
PLAYBACK_FAILURE = 'پخش از خروجی سیستم ناموفق بود.'


class SampleList(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        source = dict(attrs).get('src')
        if tag == 'audio' and source:
            self.sources.append(source)


def load_page(path):
    return prepare_page(path.read_text(encoding='utf-8'), path.parent)


def prepare_page(text, directory):
    parser = SampleList()
    parser.feed(text)
    samples = {}
    rejected = []
    for name in parser.sources:
        relative = unquote(name).removeprefix("./")
        clip = (directory / relative).resolve()
        if not clip.is_relative_to(directory) or clip.suffix != '.wav':
            raise ValueError(f'not a local listening sample: {name}')
        try:
            with wave.open(str(clip)) as wav:
                if wav.getnframes() == 0:
                    raise ValueError('no samples')
                samples[relative] = (clip, wav.getnframes() / wav.getframerate())
        except (OSError, ValueError, wave.Error, EOFError) as error:
            rejected.append(f'unreadable listening sample: {name} ({str(error) or type(error).__name__})')
    for warning in rejected:
        print(warning, file=sys.stderr)
    closing_body = list(re.finditer(r'</body\s*>', text, re.I))
    if not samples or not closing_body:
        raise ValueError('the listening page needs audio samples and a closing body tag')
    end = closing_body[-1].start()
    text = text[:end] + '<script src="/listening-player.js" defer></script>\n' + text[end:]
    return text.encode(), samples


def benchmark_page(directory):
    samples = []
    for index, path in enumerate(sorted(directory.glob('*/*/p*.wav')), 1):
        if not path.is_file() or not path.resolve().is_relative_to(directory):
            continue
        name = path.relative_to(directory).as_posix()
        samples.append(f'<p id="sample-{index}" dir="ltr">{escape(name)}</p>'
                       f'<audio controls preload="none" aria-labelledby="sample-{index}" src="{quote(name)}"></audio>')
    if not samples:
        raise ValueError('no benchmark WAV files found; run the benchmark or supply --page')
    text = ('<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8">'
            '<title>نمونه‌های تبدیل متن به گفتار</title></head>'
            '<body><main><h1>نمونه‌های تبدیل متن به گفتار</h1>'
            + "\n".join(samples) + '</main></body></html>')
    return prepare_page(text, directory)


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
        self.sample = None
        self.error = None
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
        self.sample = None

    def stop(self):
        with self.lock:
            self._stop()
            self.error = None

    def status(self):
        return self.snapshot()['sample']

    def snapshot(self):
        with self.lock:
            if self.job is not None:
                result = self.job.poll()
                if result is not None:
                    self.error = PLAYBACK_FAILURE if result else None
                    self._stop()
            return {'sample': self.sample, 'error': self.error}

    def play(self, sample, path):
        with self.lock:
            self._stop()
            self.error = None
            self.job = subprocess.Popen(['pw-play', str(path)],
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            try:
                code = self.job.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                self.sample = sample
                return
            if code:
                self.error = PLAYBACK_FAILURE
                self._stop()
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
            elif path == '/local-playback/status':
                self._json(200, {**speaker.snapshot(), 'samples': list(samples)})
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
            if isinstance(name, str):
                name = unquote(name).removeprefix('./')
            if not isinstance(name, str) or name not in samples:
                self._json(404, {'error': 'sample_not_found'})
                return
            path, seconds = samples[name]
            try:
                speaker.play(name, path)
            except OSError:
                self._json(503, {'error': 'speaker_unavailable'})
                return
            active = speaker.status()
            self._json(200, {'playing': active is not None, 'sample': active, 'seconds': seconds})

    return ListeningHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8838)
    parser.add_argument('--page', type=Path, help='local HTML page with audio samples')
    active_audio = PUBLISHED_BENCHMARK_AUDIO if PUBLISHED_BENCHMARK_AUDIO.is_dir() else BENCHMARK_AUDIO
    parser.add_argument('--audio-dir', type=Path,
                        help='show WAV files from this benchmark directory when the saved page is unavailable')
    args = parser.parse_args()
    try:
        if args.page:
            page, samples = load_page(args.page.resolve())
        elif args.audio_dir is None and DEFAULT_PAGE.is_file():
            try:
                page, samples = load_page(DEFAULT_PAGE.resolve())
            except (OSError, ValueError) as error:
                print(error, file=sys.stderr)
                page, samples = benchmark_page(active_audio.resolve())
        else:
            page, samples = benchmark_page((args.audio_dir or active_audio).resolve())
    except (OSError, ValueError, wave.Error) as error:
        parser.error(str(error))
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
