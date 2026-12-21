import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.prepare_stage2_cluster_labels import build_gmdl_labels, load_checkpoint_features


class PrepareStage2ClusterLabelsTests(unittest.TestCase):
    def scene_fixture(self):
        points = np.linspace(0, 1, 97, dtype=np.float32)
        xyz = np.stack([points, (points * 17) % 1, (points * 7) % 1], axis=1)
        feat = np.stack([np.sin(points * 13), np.cos(points * 7), np.sin(points * 3)], axis=1)
        return xyz, feat

    def test_labels_match_original_gmdl_feat(self):
        xyz, feat = self.scene_fixture()
        feat /= np.linalg.norm(feat, axis=1, keepdims=True)
        labels, metadata = build_gmdl_labels(xyz, feat)
        expected = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]
        np.testing.assert_array_equal(labels, expected)
        self.assertEqual(metadata["candidate_edges"], 96)
        self.assertEqual(metadata["accepted_edges"], 93)

    def test_cli_writes_training_labels_without_pseudo_labels(self):
        xyz, feat = self.scene_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            params = [None] * 14
            params[1] = torch.from_numpy(xyz)
            params[7] = torch.from_numpy(feat)
            checkpoint = root / "sample_original.pth"
            torch.save((tuple(params), 30000), checkpoint)
            script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_stage2_cluster_labels.py"
            args = [
                sys.executable, str(script), "--scenes", "sample",
                "--checkpoint_template", str(root / "{scene}_original.pth"),
                "--output_dir", str(root / "labels"),
            ]
            subprocess.run(args, check=True, capture_output=True)
            result = root / "labels" / "gmdl_feat" / "sample" / "cluster_labels.npy"
            stored = np.load(result)
            expected, _ = build_gmdl_labels(*load_checkpoint_features(str(checkpoint)))
            self.assertEqual(stored.dtype, np.int32)
            np.testing.assert_array_equal(stored, expected)
            subprocess.run([*args, "--resume"], check=True, capture_output=True)
            np.testing.assert_array_equal(np.load(result), stored)

            default = root / "outputs" / "stage1" / "sample" / "checkpoint_final.pth"
            default.parent.mkdir(parents=True)
            checkpoint.rename(default)
            subprocess.run(
                [sys.executable, str(script), "--scenes", "sample", "--output_dir", "default_labels"],
                cwd=root, check=True, capture_output=True,
            )
            default_result = root / "default_labels" / "gmdl_feat" / "sample" / "cluster_labels.npy"
            np.testing.assert_array_equal(np.load(default_result), stored)


if __name__ == "__main__":
    unittest.main()
