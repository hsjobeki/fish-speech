import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from fish_speech.models.text2semantic.fish_omni.model import iter_checkpoint_tensors


def write_sharded(directory: Path, shards: dict[str, dict[str, torch.Tensor]]) -> None:
    weight_map = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(directory / shard))
        weight_map.update({key: shard for key in tensors})
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


class TestIterCheckpointTensors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_yields_every_tensor_outside_the_skipped_prefixes(self):
        backbone = {
            "model.a": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "model.b": torch.ones(4, dtype=torch.bfloat16),
        }
        decoder = {"audio_decoder.c": torch.full((3,), 7, dtype=torch.int64)}
        write_sharded(
            self.dir,
            {"model-1.safetensors": {**backbone, **decoder}},
        )

        got = dict(iter_checkpoint_tensors(self.dir, skip_prefixes=("audio_decoder.",)))

        self.assertEqual(sorted(got), sorted(backbone))
        for key, tensor in backbone.items():
            self.assertTrue(torch.equal(got[key], tensor))
            self.assertEqual(got[key].dtype, tensor.dtype)

    def test_does_not_read_a_shard_that_holds_only_skipped_tensors(self):
        write_sharded(
            self.dir,
            {
                "model-1.safetensors": {"model.a": torch.zeros(2)},
                "model-2.safetensors": {"audio_decoder.c": torch.zeros(2)},
            },
        )
        # Reading this shard would now fail: it is no safetensors file.
        (self.dir / "model-2.safetensors").write_bytes(b"not a safetensors file")

        got = dict(iter_checkpoint_tensors(self.dir, skip_prefixes=("audio_decoder.",)))

        self.assertEqual(list(got), ["model.a"])

    def test_reads_a_single_unsharded_file(self):
        save_file({"model.a": torch.ones(3)}, str(self.dir / "model.safetensors"))

        got = dict(iter_checkpoint_tensors(self.dir, skip_prefixes=()))

        self.assertTrue(torch.equal(got["model.a"], torch.ones(3)))


if __name__ == "__main__":
    unittest.main()
