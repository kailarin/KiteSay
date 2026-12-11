import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
import wave

import blind_listening as listening


class BlindListeningTests(unittest.TestCase):
    def pack(self, folder):
        root = Path(folder)
        for name, signal in (("first", b"\0\0\1\1"), ("second", b"\1\1\2\2")):
            with wave.open(str(root / f"{name}.wav"), "wb") as clip:
                clip.setparams((1, 2, 24000, 2, "NONE", "not compressed"))
                clip.writeframes(signal)
        source = root / "source.json"
        source.write_text(json.dumps([
            dict(id="first-sample", spoken="متن <نمونه>", ordinary="first.wav", clear="second.wav"),
            dict(id="second-sample", spoken="گفتار دوم", ordinary="second.wav", clear="first.wav"),
        ], ensure_ascii=False), encoding="utf-8")
        path = root / "exam"
        listening.build_exam(source, path, rng=random.Random(42))
        return path

    def test_order_and_identity_persist_and_answers_require_the_same_exam(self):
        with TemporaryDirectory() as folder:
            path = self.pack(folder)
            old = listening.load_exam(path)
            fresh = listening.load_exam(path)
            self.assertEqual((fresh.id, fresh.rows), (old.id, old.rows))
            self.assertEqual({row["order"]["الف"]["register"] for row in old.rows}, {"ordinary", "clear"})
            page = listening.render_exam(old).decode()
            self.assertIn(f'data-exam-id="{old.id}"', page)
            self.assertIn("متن &lt;نمونه&gt;", page)
            self.assertNotIn("ordinary", page)
            listening.verify_responses(old, f"شناسهٔ آزمون: {old.id}\n\nنمونهٔ ۱")
            with self.assertRaisesRegex(ValueError, "شناسه"):
                listening.verify_responses(old, "شناسهٔ آزمون: wrong\n")

    def test_published_order_cannot_change_under_the_same_id(self):
        with TemporaryDirectory() as folder:
            path = self.pack(folder)
            identity = path / "assignment.json"
            payload = json.loads(identity.read_text(encoding="utf-8"))
            first = payload["pairs"][0]["order"]
            first["الف"], first["ب"] = first["ب"], first["الف"]
            identity.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "شناسه"):
                listening.load_exam(path)
