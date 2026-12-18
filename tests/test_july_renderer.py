import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


class JulyRendererTests(unittest.TestCase):
    def test_dense_features_preserve_geometry_and_opacity_without_rgb(self):
        calls = []

        class Rasterizer:
            def __init__(self, raster_settings):
                self.settings = raster_settings

            def __call__(self, **kwargs):
                calls.append(kwargs)
                features = kwargs["language_feature_precomp"]
                return torch.zeros(3, 1, 1), features.mean(dim=0)[:, None, None], torch.ones(2)

        extension = SimpleNamespace(
            GaussianRasterizationSettings=lambda **kwargs: kwargs,
            GaussianRasterizer=Rasterizer,
        )
        spec = importlib.util.spec_from_file_location(
            "render_attention", Path(__file__).resolve().parents[1] / "gaussian_renderer/render_attention.py"
        )
        renderer = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"diff_gaussian_rasterization": extension}):
            spec.loader.exec_module(renderer)

        xyz = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        opacity = torch.tensor([[0.25], [0.75]])
        features = torch.tensor([[2.0, -0.5], [1.0, 0.2]], requires_grad=True)
        pc = SimpleNamespace(get_xyz=xyz, get_opacity=opacity, get_scaling=torch.ones(2, 3),
                             get_rotation=torch.zeros(2, 4), active_sh_degree=0)
        pipe = SimpleNamespace(compute_cov3D_python=False, debug=False)
        camera = SimpleNamespace(FoVx=1, FoVy=1, image_height=1, image_width=1,
                                 world_view_transform=torch.eye(4), full_proj_transform=torch.eye(4),
                                 camera_center=torch.zeros(3))
        cpu_zeros, cpu_zeros_like = torch.zeros, torch.zeros_like

        def zeros(*args, **kwargs):
            return cpu_zeros(*args, **(kwargs | {"device": "cpu"}))

        def zeros_like(*args, **kwargs):
            return cpu_zeros_like(*args, **(kwargs | {"device": "cpu"}))

        with patch.object(torch, "zeros", zeros), patch.object(torch, "zeros_like", zeros_like):
            result = renderer.render_attention_features(
                camera, pc, pipe, torch.tensor([0., 0., 0.]), features, render_rgb=False
            )
        self.assertEqual(len(calls), 9)
        for call in calls:
            torch.testing.assert_close(call["means3D"], xyz)
            torch.testing.assert_close(call["opacities"], opacity)
            torch.testing.assert_close(call["colors_precomp"], torch.zeros(2, 3))
            self.assertIsNone(call["shs"])
        torch.testing.assert_close(result["language_feature_image"][:2, 0, 0], features.mean(dim=0))
        torch.testing.assert_close(result["language_feature_image"][2:, 0, 0], torch.zeros(7))
        result["language_feature_image"].sum().backward()
        torch.testing.assert_close(features.grad, torch.full_like(features, 0.5))


if __name__ == "__main__":
    unittest.main()
