import numpy as np
import pandas as pd

from src.data.dataset import InteractionDataset
from src.data.preprocessing import build_labels, build_sessions, encode_ids, hash_id


def test_hash_id_is_stable_and_never_the_padding_bucket():
    hashes = [hash_id(i, 50) for i in range(1000)]
    assert hashes == [hash_id(str(i), 50) for i in range(1000)]
    assert min(hashes) >= 1 and max(hashes) < 50


def test_labels():
    labels = build_labels(np.array([0.1, 0.5, 1.5, 2.5]))
    assert labels["watch_completion"].tolist() == [np.float32(0.1), 0.5, 1.0, 1.0]
    assert labels["skip"].tolist() == [1, 0, 0, 0]
    assert labels["rewatch"].tolist() == [0, 0, 1, 1]
    assert labels["high_rewatch"].tolist() == [0, 0, 0, 1]


def test_sessions_split_on_gap_and_user_and_keep_every_row():
    df = pd.DataFrame({"user_id": [1, 1, 1, 2], "timestamp": [0.0, 10.0, 5000.0, 5001.0]})
    out = build_sessions(df, session_gap_seconds=1800)
    assert out["position_in_session"].tolist() == [0, 1, 0, 0]
    assert out["session_id"].nunique() == 3

    long = pd.DataFrame({"user_id": 1, "timestamp": np.arange(50.0)})
    assert len(build_sessions(long)) == 50


def test_history_holds_only_the_latest_prior_items_right_padded():
    df = pd.DataFrame({"user_id": 1, "video_id": range(5), "timestamp": np.arange(5.0), "watch_ratio": 1.0})
    df = encode_ids(build_sessions(df), 1000)
    ds, h = InteractionDataset(df, session_window=3), df["item_hash"].tolist()
    assert ds[0]["session_history"].tolist() == [0, 0, 0]
    assert ds[2]["session_history"].tolist() == [h[0], h[1], 0]
    assert ds[4]["session_history"].tolist() == [h[1], h[2], h[3]]
    assert [int(ds[i]["session_len"]) for i in range(5)] == [0, 1, 2, 3, 3]


def test_history_never_crosses_sessions(interactions):
    ds = InteractionDataset(interactions, session_window=4)
    batch = ds.__getitems__(range(len(ds)))
    for i, (sid, pos) in enumerate(zip(interactions["session_id"], interactions["position_in_session"])):
        same = interactions[(interactions["session_id"] == sid) & (interactions["position_in_session"] < pos)]
        expected = same["item_hash"].tolist()[-4:]
        assert batch["session_history"][i].tolist() == expected + [0] * (4 - len(expected))
