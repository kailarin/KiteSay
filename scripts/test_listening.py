from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import wave


LISTENING = run_path(str(Path(__file__).with_name("serve-listening.py")))


class ListeningTests(unittest.TestCase):
    def test_valid_audio_survives_an_unreadable_neighbour(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "broken.wav").touch()
            with wave.open(str(root / "good.wav"), "wb") as sample:
                sample.setparams((1, 2, 100, 2, "NONE", "not compressed"))
                sample.writeframes(b"\0\1\2\3")
            _, samples = LISTENING["prepare_page"](
                '<body><audio src="broken.wav"></audio><audio src="./good.wav"></audio></body>', root)
            self.assertEqual(list(samples), ["good.wav"])

    def test_status_follows_the_shared_player_process(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = LISTENING["subprocess"].TimeoutExpired("player", .2)
        speaker = LISTENING["Speaker"]()
        with patch.object(LISTENING["subprocess"], "Popen", return_value=process):
            speaker.play("first.wav", Path("/first.wav"))
            self.assertEqual(speaker.status(), "first.wav")
            process.poll.return_value = 0
            self.assertIsNone(speaker.status())

    def test_a_player_that_starts_and_then_fails_reports_an_error(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = LISTENING["subprocess"].TimeoutExpired("player", .2)
        speaker = LISTENING["Speaker"]()
        with patch.object(LISTENING["subprocess"], "Popen", return_value=process):
            speaker.play("first.wav", Path("/first.wav"))
            process.poll.return_value = 4
            self.assertIsNone(speaker.status())
            self.assertEqual(getattr(speaker, "error", None), "پخش از خروجی سیستم ناموفق بود.")
