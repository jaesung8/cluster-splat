import importlib.util
from pathlib import Path
import unittest

import torch

spec = importlib.util.spec_from_file_location(
    "cross_attention", Path(__file__).resolve().parents[1] / "scene/cross_attention.py"
)
assert spec is not None and spec.loader is not None
attention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attention)


class AttentionTests(unittest.TestCase):
    def test_position_is_added_before_self_and_cross_attention(self):
        width = 64
        position = attention.PositionEmbeddingSine(width)
        self_attention = attention.SelfAttention(width).eval()
        cross_attention = attention.BiDirectionalCrossAttention(width).eval()
        coordinates = torch.tensor([[0.0, 0.0, 0.0], [0.4, -0.2, 1.0], [0.1, 0.3, -1.0]])
        tokens = torch.arange(3 * width, dtype=torch.float32).reshape(3, width) / 100
        text = torch.arange(10 * width, dtype=torch.float32).reshape(2, 5, width) / 100

        embedding = position(coordinates)
        torch.testing.assert_close(
            embedding[0], torch.tensor(([0.] * 10 + [1.] * 10 + [0.]) * 2 + [0.] * 11 + [1.] * 11)
        )
        cluster = self_attention(tokens + embedding).unsqueeze(0).expand(2, -1, -1)
        cluster_q = cluster.transpose(0, 1)
        text_kv = text.transpose(0, 1)
        update = cross_attention.cross_ct(cluster_q, text_kv, text_kv)[0].transpose(0, 1)
        expected = cross_attention.norm_ct(cluster + update)
        torch.testing.assert_close(cross_attention(cluster, text), expected)
        self.assertEqual(
            set(cross_attention.state_dict()),
            {"cross_ct.in_proj_weight", "cross_ct.in_proj_bias",
             "cross_ct.out_proj.weight", "cross_ct.out_proj.bias",
             "norm_ct.weight", "norm_ct.bias"},
        )


if __name__ == "__main__":
    unittest.main()
