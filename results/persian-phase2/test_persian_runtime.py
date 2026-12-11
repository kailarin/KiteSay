from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

import persian_runtime as runtime


class ReferenceLoadingTests(TestCase):
    def test_reference_checkpoint_is_deserialized_once(self):
        names = ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")
        groups = {name: {"weight": torch.full((1, 1), float(index))}
                  for index, name in enumerate(names, 1)}

        def initialize_model(*, repo_id, config, model):
            network = torch.nn.Module()
            for name in names:
                network.add_module(name, torch.nn.Linear(1, 1, bias=False))
            for name, weights in torch.load(model, map_location="cpu", weights_only=True).items():
                network.get_submodule(name).load_state_dict(weights)
            return network

        with TemporaryDirectory() as folder:
            reference = Path(folder)
            (reference / "config.json").write_text("{}", encoding="utf-8")
            torch.save(torch.zeros((510, 1, 256)), reference / "voice.pt")
            checkpoint = reference / "model.pth"
            torch.save(groups, checkpoint)
            hashes = {path.name: runtime.digest(path) for path in reference.iterdir()}
            with patch.object(runtime, "REFERENCE", reference), patch.object(runtime, "REFERENCE_HASHES", hashes), \
                    patch.object(runtime, "KModel", side_effect=initialize_model), \
                    patch.object(torch, "load", wraps=torch.load) as load:
                loaded, _, _ = runtime.load_start(reference, "cpu", "reference")
            checkpoint_reads = [call for call in load.call_args_list if str(call.args[0]) == str(checkpoint)]
            self.assertEqual(len(checkpoint_reads), 1)
        for name, weights in groups.items():
            self.assertTrue(torch.equal(loaded.get_submodule(name).weight, weights["weight"]))
