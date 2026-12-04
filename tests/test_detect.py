import os
import sys
import types
from collections import namedtuple

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:  # joblib is only needed by detect.main(); stub it so Responder is importable
    import joblib  # noqa: F401
except ModuleNotFoundError:
    sys.modules["joblib"] = types.ModuleType("joblib")

from detect import Responder

Row = namedtuple("Row", "src t_start deauth_rate fps frac_bcast rssi_mean rssi_std")


def _row(src, ts):
    return Row(src=src, t_start=ts, deauth_rate=20.0, fps=30.0,
               frac_bcast=0.5, rssi_mean=-50.0, rssi_std=2.0)


def _responder(tmp_path, **kw):
    alert_log = str(tmp_path / "alerts.jsonl")
    blocklist = str(tmp_path / "blocked.txt")
    opts = {"protected": [], "wips": False, "cooldown": 10, "label_fn": lambda t: f"t={t}"}
    opts.update(kw)
    return Responder(alert_log, blocklist, opts["protected"], opts["wips"],
                     opts["cooldown"], opts["label_fn"]), alert_log, blocklist


def test_ids_mode_raises_alert(tmp_path):
    resp, alert_log, blocklist = _responder(tmp_path)
    resp.handle(_row("aa", 5), 0.9)
    assert resp.n_alerts == 1
    assert not os.path.exists(blocklist)
    with open(alert_log) as f:
        assert '"src": "aa"' in f.read()


def test_cooldown_suppresses_repeats(tmp_path):
    resp, _, _ = _responder(tmp_path, cooldown=10)
    resp.handle(_row("aa", 5), 0.9)
    resp.handle(_row("aa", 6), 0.9)
    assert resp.n_alerts == 1
    assert resp.suppressed["aa"] == 1


def test_wips_blocks_and_writes_file(tmp_path):
    resp, _, blocklist = _responder(tmp_path, wips=True, cooldown=0)
    resp.handle(_row("aa", 5), 0.9)
    assert "aa" in resp.blocked
    with open(blocklist) as f:
        assert f.read().strip() == "aa"


def test_wips_protected_mac_not_blocked(tmp_path):
    resp, _, blocklist = _responder(tmp_path, wips=True, cooldown=0,
                                    protected=["AA:BB:CC:DD:EE:FF"])
    resp.handle(_row("aa:bb:cc:dd:ee:ff", 5), 0.9)
    assert resp.blocked == set()
    assert not os.path.exists(blocklist)


def test_wips_already_blocklisted(tmp_path):
    resp, alert_log, blocklist = _responder(tmp_path, wips=True, cooldown=0)
    resp.handle(_row("aa", 5), 0.9)
    resp.handle(_row("aa", 6), 0.9)
    assert resp.n_alerts == 2
    assert "aa" in resp.blocked
    with open(blocklist) as f:
        assert f.read().split() == ["aa"]
    with open(alert_log) as f:
        lines = f.readlines()
    assert len(lines) == 2
    assert '"already blocklisted"' in lines[1]