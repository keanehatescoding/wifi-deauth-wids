import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from features import BCAST, build_windows


def _row(time, src, dst, ftype, subtype, rssi, label=0, run=0):
    return {"time": time, "src": src, "dst": dst, "type": ftype, "subtype": subtype,
            "rssi": rssi, "label": label, "run": run}


def test_build_windows_computes_features_and_label():
    df = pd.DataFrame([
        _row(0.1, "aa", BCAST, 0, 8, -40.0),
        _row(0.2, "aa", BCAST, 0, 8, -42.0),
        _row(1.1, "aa", BCAST, 0, 12, -50.0, label=1),
        _row(1.2, "aa", BCAST, 0, 12, -52.0, label=1),
        _row(1.3, "aa", "bb", 0, 10, -54.0, label=1),
    ])
    w = build_windows(df, 1.0).sort_values("win").reset_index(drop=True)

    assert len(w) == 2
    first, second = w.iloc[0], w.iloc[1]

    assert first["n_frames"] == 2
    assert first["fps"] == 2.0
    assert first["n_deauth"] == 0
    assert first["frac_deauth"] == 0.0
    assert first["frac_bcast"] == 1.0
    assert first["frac_mgmt"] == 1.0
    assert first["n_uniq_dst"] == 1
    assert first["rssi_mean"] == pytest.approx(-41.0)

    assert second["n_frames"] == 3
    assert second["deauth_rate"] == 3.0
    assert second["frac_deauth"] == 1.0
    assert second["n_uniq_dst"] == 2
    assert second["y"] == 1


def test_label_rule_requires_three_attack_frames():
    df = pd.DataFrame([
        _row(0.1, "aa", BCAST, 0, 12, -50.0, label=1),
        _row(0.2, "aa", BCAST, 0, 12, -51.0, label=1),
    ])
    w = build_windows(df, 1.0)
    assert w["n_attack"].iloc[0] == 2
    assert w["y"].iloc[0] == 0


def test_missing_run_column_defaults_to_zero():
    df = pd.DataFrame([_row(0.1, "aa", BCAST, 0, 8, -40.0)]).drop(columns=["run"])
    w = build_windows(df, 1.0)
    assert "run" in w
    assert w["run"].iloc[0] == 0


def test_nan_rssi_is_filled():
    df = pd.DataFrame([
        _row(0.1, "aa", BCAST, 0, 8, float("nan")),
        _row(0.2, "aa", BCAST, 0, 8, float("nan")),
    ])
    w = build_windows(df, 1.0)
    assert w["rssi_mean"].iloc[0] == -100.0
    assert w["rssi_std"].iloc[0] == 0.0


def test_single_frame_window_has_zero_std():
    df = pd.DataFrame([_row(0.1, "aa", BCAST, 0, 8, -40.0)])
    w = build_windows(df, 1.0)
    assert w["rssi_std"].iloc[0] == 0.0


@pytest.mark.parametrize("bad", [0, -1.0, float("inf"), float("nan")])
def test_invalid_window_rejected(bad):
    df = pd.DataFrame([_row(0.1, "aa", BCAST, 0, 8, -40.0)])
    with pytest.raises(ValueError):
        build_windows(df, bad)


def test_empty_frame_log_returns_empty():
    df = pd.DataFrame([_row(0.1, "aa", BCAST, 0, 8, -40.0)]).iloc[0:0]
    w = build_windows(df, 1.0)
    assert w.empty