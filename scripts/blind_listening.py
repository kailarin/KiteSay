"""Create, serve or verify a fixed, local blind listening exam."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from random import SystemRandom
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_PACK = ROOT / "results/persian-phase2/evaluation-blind-pronunciation-8"
DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
SLOTS = ("الف", "ب")
REGISTERS = ("ordinary", "clear")
HEADER = "شناسهٔ آزمون: "


@dataclass
class Exam:
    id: str
    rows: list
    clips: dict


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_exam(folder):
    assignment = read_json(folder / "assignment.json")
    rows = assignment["pairs"] if isinstance(assignment, dict) else assignment
    if not rows or [row["pair"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("ترتیب نمونه‌های آزمون معتبر نیست.")
    if len({row["sample"] for row in rows}) != len(rows):
        raise ValueError("شناسهٔ نمونه‌ها تکراری است.")
    legacy_text = {}
    if any("spoken" not in row for row in rows):
        candidates = read_json(ROOT / "bench/spoken-reference-candidates.json")["candidates"]
        legacy_text = {row["id"]: row["spoken_reference_candidate"] for row in candidates}
    rows = [dict(row, spoken=row.get("spoken") or legacy_text[row["sample"]]) for row in rows]
    clips, fingerprints = {}, {}
    audio = (folder / "audio").resolve()
    for row in rows:
        order = row["order"]
        if set(order) != set(SLOTS) or {item["register"] for item in order.values()} != set(REGISTERS):
            raise ValueError("جایگاه صداهای آزمون معتبر نیست.")
        for slot in SLOTS:
            name = order[slot]["file"]
            path = (audio / name).resolve()
            if (Path(name).name != name or path.parent != audio or path.suffix != ".wav" or name in clips):
                raise ValueError("نام فایل صوتی آزمون معتبر نیست.")
            digest = sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(65536), b""):
                    digest.update(block)
            clips[name] = path
            fingerprints[name] = digest.hexdigest()
    contents = json.dumps([rows, fingerprints], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    exam_id = sha256(contents.encode("utf-8")).hexdigest()[:24]
    if isinstance(assignment, dict) and assignment["id"] != exam_id:
        raise ValueError("ترتیب، متن یا صدا با شناسهٔ ثبت‌شدهٔ آزمون تطبیق ندارد.")
    return Exam(exam_id, rows, clips)


def build_exam(source, destination, *, rng=None):
    if destination.exists() or destination.is_symlink():
        raise ValueError("پوشهٔ آزمون از قبل وجود دارد.")
    entries = read_json(source)
    rng = rng if rng is not None else SystemRandom()
    rng.shuffle(entries)
    first = [REGISTERS[index % 2] for index in range(len(entries))]
    rng.shuffle(first)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage:
        pack = Path(stage) / "exam"
        (pack / "audio").mkdir(parents=True)
        rows = []
        for index, (entry, first_register) in enumerate(zip(entries, first, strict=True), 1):
            order = {}
            other = REGISTERS[1 - REGISTERS.index(first_register)]
            for number, (slot, register) in enumerate(zip(SLOTS, (first_register, other), strict=True), 1):
                original = source.parent / entry[register]
                if original.suffix != ".wav":
                    raise ValueError("فایل صوتی باید قالب WAV داشته باشد.")
                name = f"{index:02}-{number}.wav"
                copyfile(original, pack / "audio" / name)
                order[slot] = dict(register=register, file=name)
            rows.append(dict(pair=index, sample=entry["id"], spoken=entry["spoken"], order=order))
        assignment = pack / "assignment.json"
        assignment.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        exam_id = load_exam(pack).id
        assignment.write_text(json.dumps(dict(id=exam_id, pairs=rows), ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
        pack.rename(destination)
    return exam_id


def verify_responses(exam, text):
    if text.lstrip("\ufeff").partition("\n")[0].strip() != HEADER + exam.id:
        raise ValueError("شناسهٔ پاسخ‌ها با شناسهٔ این آزمون تطبیق ندارد.")


def render_exam(exam):
    page = HERE.joinpath("blind-listening.html").read_text(encoding="utf-8")
    card = HERE.joinpath("blind-listening-card.html").read_text(encoding="utf-8")
    cards = []
    for row in exam.rows:
        pair = str(row["pair"])
        rendered = card.replace("{{PAIR}}", pair).replace("{{PAIR_FA}}", pair.translate(DIGITS))
        rendered = rendered.replace("{{FILE_A}}", escape(row["order"]["الف"]["file"]))
        rendered = rendered.replace("{{FILE_B}}", escape(row["order"]["ب"]["file"]))
        cards.append(rendered.replace("{{SPOKEN}}", escape(row["spoken"])))
    return page.replace("{{EXAM_ID}}", exam.id).replace("{{PAIRS}}", "".join(cards)).encode("utf-8")


def list_outputs():
    result = subprocess.run(["wpctl", "status"], capture_output=True, text=True, timeout=3, check=True)
    devices = [("خروجی پیش‌فرض سیستم", "")]
    sinks = False
    for line in result.stdout.splitlines():
        if "Sinks:" in line:
            sinks = True
            continue
        if sinks and ("Sources:" in line or "Filters:" in line):
            break
        match = re.search(r'\b(\d+)\.\s+(.*?)\s+\[vol:', line) if sinks else None
        if match:
            info = subprocess.run(["wpctl", "inspect", match[1]], capture_output=True, text=True, timeout=2)
            name = re.search(r'\bnode.name\s*=\s*"([^"]+)"', info.stdout)
            if name:
                devices.append((match[2].strip(), name[1]))
    return devices


class Player:
    def __init__(self, exam):
        self.exam = exam
        self.lock = Lock()
        self.process = None
        self.token = 0
        self.outputs = []

    def refresh(self):
        with self.lock:
            self.outputs = list_outputs()
            return self.outputs

    def stop(self):
        with self.lock:
            self._stop()

    def _stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=2)
            self.process = None

    def play(self, pair, slot, device):
        if type(pair) is not int or not 1 <= pair <= len(self.exam.rows) or type(slot) is not int or slot not in (1, 2):
            raise ValueError("شمارهٔ نمونه یا صدا معتبر نیست.")
        with self.lock:
            if device and device not in {name for _, name in self.outputs}:
                raise ValueError("خروجی صدا را دوباره انتخاب کنید.")
            self._stop()
            command = ["pw-play", "--media-role", "Music"]
            if device:
                command += ["--target", device]
            name = self.exam.rows[pair - 1]["order"][SLOTS[slot - 1]]["file"]
            self.process = subprocess.Popen([*command, str(self.exam.clips[name])],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.token += 1
            return self.token

    def state(self):
        with self.lock:
            code = self.process.poll() if self.process is not None else 0
            return dict(token=self.token, playing=code is None,
                        error="پخش ناموفق بود. خروجی صدا را بررسی کنید." if code else "")


def handler_for(exam, player, address):
    page = render_exam(exam)

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, payload, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, response, status=200):
            self.send_content(json.dumps(response, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

        def do_GET(self):
            if self.headers.get("Host") != address:
                self.send_json({"error": "درخواست محلی معتبر نیست."}, 403)
                return
            route = urlsplit(self.path).path
            try:
                if route == "/":
                    self.send_content(page, "text/html; charset=utf-8")
                elif route == "/api/outputs":
                    self.send_json({"devices": player.refresh()})
                elif route == "/api/state":
                    self.send_json(player.state())
                elif route.startswith("/audio/") and route[7:] in exam.clips:
                    self.send_content(exam.clips[route[7:]].read_bytes(), "audio/wav")
                else:
                    self.send_json({"error": "صفحه پیدا نشد."}, 404)
            except (OSError, subprocess.SubprocessError):
                self.send_json({"error": "دسترسی به صدا برقرار نشد."}, 503)

        def do_POST(self):
            if self.headers.get("Host") != address or self.headers.get("Origin") != f"http://{address}":
                self.send_json({"error": "درخواست محلی معتبر نیست."}, 403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 512:
                    raise ValueError("نامعتبر")
                data = json.loads(self.rfile.read(size))
                if self.path == "/api/play":
                    self.send_json({"token": player.play(data["pair"], data["slot"], data["device"])})
                elif self.path == "/api/stop":
                    player.stop()
                    self.send_json({"stopped": True})
                else:
                    self.send_json({"error": "صفحه پیدا نشد."}, 404)
            except (ValueError, TypeError, KeyError):
                self.send_json({"error": "انتخاب صدا یا خروجی معتبر نیست."}, 400)
            except (OSError, subprocess.SubprocessError):
                self.send_json({"error": "پخش از خروجی سیستم ممکن نشد."}, 503)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--port", type=int, default=17684)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build-from", type=Path, help="JSON list of sample IDs, spoken texts and paired WAV paths")
    action.add_argument("--check-responses", type=Path)
    args = parser.parse_args()
    try:
        if args.build_from:
            print(build_exam(args.build_from, args.pack))
            return
        exam = load_exam(args.pack)
        if args.check_responses:
            verify_responses(exam, args.check_responses.read_text(encoding="utf-8"))
            print(exam.id)
            return
        player = Player(exam)
        address = f"127.0.0.1:{args.port}"
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(exam, player, address)) as server:
            print(f"http://{address}/", flush=True)
            try:
                server.serve_forever()
            finally:
                player.stop()
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
