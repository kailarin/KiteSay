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


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / 'listen').mkdir()
        (self.root / 'texts.json').write_text('["هنوز؟ <b>"]', encoding='utf-8')
        for key in ('before', 'after', 'extra'):
            with wave.open(str(self.root / 'listen' / f'01-{key}.wav'), 'wb') as sample:
                sample.setparams((1, 2, 24000, 2, 'NONE', 'not compressed'))
                sample.writeframes(b'\0\1\2\3')

    def test_pair_and_web_controls(self):
        html, samples = LISTENING['comparison_page'](self.root)
        self.assertEqual(list(samples), ['01-before.wav', '01-after.wav'])
        self.assertIn(b'&lt;b&gt;', html)
        self.assertIn(b'value="50"', html)
        self.assertIn(b'/local-playback', html)
        self.assertNotIn(b'<audio', html)

    def test_custom_display_order(self):
        (self.root / 'versions.json').write_text('{"extra":"C","after":"B","before":"A"}')
        html, samples = LISTENING['comparison_page'](self.root)
        self.assertEqual(list(samples), ['01-extra.wav', '01-after.wav', '01-before.wav'])
        self.assertEqual(html.count(b'data-id='), 3)

    def test_missing_audio_blocks_incomplete_comparison(self):
        (self.root / 'listen/01-after.wav').unlink()
        with self.assertRaises(ValueError):
            LISTENING['comparison_page'](self.root)

    def test_version_cannot_escape_directory(self):
        (self.root / 'versions.json').write_text('{"../file":"A"}')
        with self.assertRaises(ValueError):
            LISTENING['comparison_page'](self.root)

    def test_last_pack_reopens_from_another_directory(self):
        pointer = self.root / 'local' / 'saved.json'
        LISTENING['remember_pack'](self.root, pointer)
        location = Path(LISTENING['json'].loads(pointer.read_text()))
        self.assertEqual(location, self.root.resolve())
        self.assertEqual(len(LISTENING['comparison_page'](location)[1]), 2)

    def test_volume_uses_default_device(self):
        speaker = LISTENING['Speaker']()
        with patch.object(LISTENING['subprocess'], 'Popen') as launch:
            launch.return_value.wait.return_value = 0
            speaker.play('sample.wav', Path('/sample.wav'), 50)
            self.assertEqual(launch.call_args.args[0], ['pw-play', '--volume=0.5', '/sample.wav'])
