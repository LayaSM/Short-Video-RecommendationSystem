import torch

from src.models.ranking_mmoe import MMoERankingModel, combine_score
from src.models.session_encoder import SessionEncoder
from src.models.two_tower import TwoTowerModel, in_batch_negative_loss


def test_session_encoder_uses_real_items_and_ignores_padding():
    enc = SessionEncoder(50, 8, 8).eval()
    short = enc(torch.tensor([[3, 4]]), torch.tensor([2]))
    padded = enc(torch.tensor([[3, 4, 0, 0, 0]]), torch.tensor([2]))
    other = enc(torch.tensor([[3, 5, 0, 0, 0]]), torch.tensor([2]))
    assert torch.allclose(short, padded, atol=1e-6)
    assert not torch.allclose(padded, other)


def test_session_encoder_is_zero_without_history():
    out = SessionEncoder(50, 8, 8)(torch.zeros(1, 5, dtype=torch.long), torch.tensor([0]))
    assert out.abs().sum() == 0


def test_two_tower_outputs_unit_vectors():
    vec = TwoTowerModel(50, 8).eval().encode_item(torch.tensor([1, 2, 3]))
    assert torch.allclose(vec.norm(dim=1), torch.ones(3), atol=1e-5)


def test_loss_rewards_matching_pairs_and_masks_duplicate_items():
    good = in_batch_negative_loss(torch.eye(4), temperature=0.1)
    assert good < in_batch_negative_loss(1 - torch.eye(4), temperature=0.1)
    # Every row holds the same item, so there are no negatives left to lose to.
    assert in_batch_negative_loss(torch.ones(4, 4), item_hash=torch.ones(4)).item() < 1e-6


def test_mmoe_predicts_probabilities_and_skip_lowers_the_score():
    preds = MMoERankingModel(10, 2, [8])(torch.randn(5, 10))
    assert set(preds) == set(MMoERankingModel.TASKS)
    assert all(((p >= 0) & (p <= 1)).all() and p.shape == (5,) for p in preds.values())
    weights = {"watch_completion": 0.4, "rewatch": 0.3, "high_rewatch": 0.2, "skip": 0.1}
    base = dict.fromkeys(weights, torch.tensor(0.5))
    assert combine_score({**base, "skip": torch.tensor(0.9)}, weights) < combine_score(base, weights)


def test_item_features_feed_the_item_tower_and_survive_a_checkpoint(tmp_path):
    from src.models.two_tower import load_two_tower, save_two_tower

    model = TwoTowerModel(50, 8, item_feature_dim=2).eval()
    model.set_item_features(torch.tensor([1]), torch.tensor([[5.0, -5.0]]))
    before = model.encode_item(torch.tensor([1]))
    model.set_item_features(torch.tensor([1]), torch.tensor([[0.0, 0.0]]))
    assert not torch.allclose(before, model.encode_item(torch.tensor([1])))

    save_two_tower(model, tmp_path / "m.pt")
    loaded = load_two_tower(tmp_path / "m.pt", 50, 8)
    assert torch.allclose(loaded.encode_item(torch.tensor([1, 2])), model.encode_item(torch.tensor([1, 2])))
