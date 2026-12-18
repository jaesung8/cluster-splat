import torch
from types import SimpleNamespace
from train_cluster_splat import mask_loss, batches, STEPS
from utils.eval_utils import class_metrics, referring_metrics


def test_original_focal_dice_value_and_gradient():
    x = torch.tensor([-3., 1., 0., .5, -1., 2.], requires_grad=True).reshape(2, 1, 3)
    y = torch.tensor([0., 1., 1., 0., 1., 0.]).reshape_as(x)
    loss = mask_loss(x, y)
    torch.testing.assert_close(loss, torch.tensor(.3617688715457916))
    gradient, = torch.autograd.grad(loss, x)
    torch.testing.assert_close(gradient.flatten(), torch.tensor([
        .0018372107, -.0210709367, -.0316139609, .0423390716, -.0359803885, .0715186745
    ]))


def test_full_sampling_without_empty_updates():
    assert STEPS == 10_000
    cams = [SimpleNamespace(sentence=list(range(n))) for n in (13, 0, 4)]
    iterator = batches(cams)
    for _ in range(3):
        pairs = [(v, i) for v, ids in [next(iterator) for _ in range(3)] for i in ids]
        assert sorted(pairs) == [(v, i) for v, cam in enumerate(cams) for i in cam.sentence]


def test_class_ignores_background_and_absent_targets():
    result = class_metrics(torch.tensor([0, 1, 2, 2, 2, 1]), torch.tensor([3, 1, 1, 2, 3, 1]))
    assert result['3d_miou'] == .5
    assert abs(result['3d_macc'] - 2/3) < 1e-6


def test_referring_queries_keep_top1_and_exclude_missing():
    obj = torch.tensor([1, 1, 2, 3, 4, 1])
    labels = torch.tensor([0, 0, 0, 0, 1, 1])
    scores = lambda text: torch.tensor([[2., 1.]])
    results = referring_metrics(obj, labels, [(2, 'a'), (4, 'b'), (8, 'absent')], scores)
    assert results['queries'] == 2
    assert results['3d_miou'] == .125
    assert results['3d_macc025'] == .5


def test_july_optimizer_updates_only_the_four_trainable_groups():
    from torch import nn
    from train_cluster_splat import make_optimizer
    model = SimpleNamespace(cluster_features=nn.Parameter(torch.ones(2, 64)),
                            mlp1=nn.Linear(2, 2), cross_attention=nn.Linear(2, 2),
                            cluster_self_attention=nn.Linear(2, 2))
    head = SimpleNamespace(scorer_mlp=nn.Linear(4, 1))
    optimizer = make_optimizer(model, head, 1e-4)
    expected = [model.cluster_features, *model.mlp1.parameters(),
                *model.cross_attention.parameters(), *head.scorer_mlp.parameters()]
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    assert list(map(id, actual)) == list(map(id, expected))
    assert all(not p.requires_grad for p in model.cluster_self_attention.parameters())
    assert all(group["lr"] == 1e-4 for group in optimizer.param_groups)


def test_save_only_the_final_step(tmp_path):
    import pytest
    from torch import nn
    from cluster_splat_model import ClusterSplatHead, ClusterSplatConfig
    from train_cluster_splat import save_checkpoint

    xyz = torch.randn(6, 3)
    labels = torch.tensor([0, 1, 0, 1, 1, 1])
    head = ClusterSplatHead(ClusterSplatConfig(2))
    head.set_cluster_labels(labels, xyz)
    model = SimpleNamespace(capture=lambda: (None, xyz), _ins_feat=torch.randn(6, 8),
                            cluster_features=nn.Parameter(torch.randn(2, 64)),
                            mlp1=nn.Linear(3, 64), cross_attention=nn.Linear(64, 64),
                            cluster_self_attention=nn.Linear(64, 64), position_embedding=nn.Identity())
    path = tmp_path / "scanrefer_scene0000_00_i10000.pth"
    with pytest.raises(ValueError):
        save_checkpoint(path, model, head, 9000, "scanrefer")
    assert not path.exists()
    save_checkpoint(path, model, head, 10_000, "scanrefer")
    assert list(tmp_path.iterdir()) == [path]
    payload = torch.load(path, weights_only=False, map_location="cpu")
    assert payload["iteration"] == 10_000 and payload["dataset"] == "scanrefer"
    loaded = ClusterSplatHead(payload["config"])
    loaded.load_from_checkpoint(payload, model._ins_feat, xyz)
    torch.testing.assert_close(loaded.cluster_labels, labels)
    for k, v in head.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)
