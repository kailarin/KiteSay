import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models/multilingual/voices.json"
WORKER = ROOT / "results/persian-phase2/foreign_voice_worker.py"
MODEL = MANIFEST.parent / "fr-FR/fr_FR-siwis-medium.onnx"


@unittest.skipUnless(MANIFEST.is_file() and MODEL.is_file(), "local French voice assets are missing")
class FrenchWorkerTests(unittest.TestCase):
    def request(self, texts):
        requests = [json.dumps(dict(locale="fr-FR", text=text, speed=.73)) for text in texts]
        result = subprocess.run([sys.executable, "-B", str(WORKER), str(MANIFEST)],
                                input="\n".join(requests) + "\n", capture_output=True, text=True,
                                encoding="utf-8", check=True)
        responses = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(responses), len(texts))
        for response in responses:
            self.assertNotIn("error", response)
            self.assertEqual(response["rate"], 22050)
            self.assertTrue(response["audio"])
        return [response["audio"] for response in responses]

    def test_repeated_requests_agree_in_one_worker_and_after_restart(self):
        phrase = "Bonjour, à bientôt !"
        first, other, repeat = self.request([phrase, "Merci beaucoup.", phrase])
        self.assertNotEqual(first, other)
        self.assertTrue(first == repeat, "the same French request produced a different waveform")
        restarted, = self.request([phrase])
        self.assertTrue(first == restarted, "a restarted worker produced a different French waveform")
