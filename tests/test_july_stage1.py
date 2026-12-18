import contextlib
import io
import random
import unittest

import numpy as np
import torch

from utils.general_utils import safe_state
from utils.instance_utils import cohesion_loss, mask_feature_mean, separation_loss


class JulyStage1Tests(unittest.TestCase):
    def test_stage1_loss_preserves_original_values_and_gradients(self):
        from train_instance import instance_feature_losses

        features = torch.tensor(
            [[[3., 0., 1.], [2., 1., 0.]], [[4., 0., 2.], [1., 3., 0.]]],
            dtype=torch.float64,
        ).requires_grad_()
        masks = torch.tensor([
            [[True, True, False], [False, False, False]],
            [[False, False, True], [True, False, False]],
            [[False, False, False], [False, True, True]],
        ])
        silhouette = torch.tensor([[1., 1., 1.], [1., 0., 0.]])
        prototypes = mask_feature_mean(features, masks, image_mask=silhouette)
        expected = cohesion_loss(features, masks, prototypes), separation_loss(prototypes)
        actual = instance_feature_losses(features, masks, silhouette)
        for old_loss, new_loss in zip(expected, actual):
            torch.testing.assert_close(new_loss, old_loss, rtol=0, atol=0)
            old_gradient, = torch.autograd.grad(old_loss, features, retain_graph=True)
            new_gradient, = torch.autograd.grad(new_loss, features, retain_graph=True)
            torch.testing.assert_close(new_gradient, old_gradient, rtol=0, atol=0)

    def test_quiet_state_does_not_reset_random_generators(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        with contextlib.redirect_stdout(io.StringIO()):
            safe_state(silent=True)
        self.assertEqual(random.getstate(), python_state)
        next_numpy_state = np.random.get_state()
        self.assertEqual(next_numpy_state[0], numpy_state[0])
        np.testing.assert_array_equal(next_numpy_state[1], numpy_state[1])
        self.assertEqual(next_numpy_state[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))


def test_rgb_checkpoint_trains_only_instance_features():
    import argparse
    import setup_paths  # noqa: F401
    from arguments import OptimizationParams
    from scene.gaussian_model import GaussianModel

    parser = argparse.ArgumentParser()
    opt = OptimizationParams(parser).extract(parser.parse_args([]))
    model = GaussianModel.__new__(GaussianModel)
    model.cluster_features = None
    xyz = torch.rand(4, 3, requires_grad=True)
    raw = (0, xyz, torch.rand(4, 1, 3), torch.rand(4, 15, 3),
           torch.rand(4, 3), torch.rand(4, 4), torch.rand(4, 1),
           torch.zeros(4), torch.zeros(4, 1), torch.zeros(4, 1), {}, 1.0)
    model.restore(raw, opt)
    assert not xyz.requires_grad
    assert model._ins_feat.shape == (4, 8)
    before = model._ins_feat.detach().clone()
    model._ins_feat.square().sum().backward()
    model.optimizer.step()
    assert not torch.equal(model._ins_feat, before)
    assert model.optimizer.param_groups[0]["params"] == [model._ins_feat]
    restored = GaussianModel.__new__(GaussianModel)
    restored.restore(model.capture(), opt)
    torch.testing.assert_close(restored.get_ins_feat, model.get_ins_feat)


def test_single_mask_needs_no_separation():
    prototypes = torch.tensor([[1., 2.]], requires_grad=True)
    value = separation_loss(prototypes)
    assert value.item() == 0
    value.backward()
    torch.testing.assert_close(prototypes.grad, torch.zeros_like(prototypes))


def test_original_separation_weights():
    prototypes = torch.tensor([[0., 0.], [1., 0.], [0., 2.]])
    # The two non-diagonal weights per row are 1 and 0.55, in distance order.
    expected = (0.5 + 0.55 / 5 + 0.5 + 0.55 / 6 + 0.2 + 0.55 / 6) / 6
    torch.testing.assert_close(separation_loss(prototypes), torch.tensor(expected))
