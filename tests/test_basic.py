"""Offline checks (no network): partition, policy look-ahead guard, release calendar."""
import pandas as pd

from scripts import config, policy, release


def test_leaves_partition_total():
    tot = sum(config.leaf_weight(l) for l in config.LEAVES)
    assert tot == 10000
    # five targets ≈ official weights (rounding of class weights: ±1)
    official = {"headline": 10000, "core": 9621, "corecore": 8872, "western": 6609, "services": 4964}
    for k, w in official.items():
        assert abs(sum(config.leaf_weight(l) for l in config.leaves_of(k)) - w) <= 1


def test_policy_not_visible_before_announcement():
    idx = pd.date_range("2026-06-01", "2026-12-01", freq="MS")
    before = policy.monthly_value("subsidy_elec", idx, asof="2026-06-01")
    after = policy.monthly_value("subsidy_elec", idx, asof="2026-06-30")
    assert before.loc["2026-08-01"] == 0          # announced 2026-06-12
    assert after.loc["2026-08-01"] == 3.5
    assert after.loc["2026-11-01"] == 0           # October usage: no subsidy announced


def test_release_calendar():
    o = release.origins(pd.Timestamp("2026-09-01"))
    assert release.last_nat(o["a"]) == pd.Timestamp("2026-09-01")
    assert release.last_nat(o["b"]) == pd.Timestamp("2026-09-01")
    assert release.last_tky(o["a"]) == pd.Timestamp("2026-09-01")
    assert release.last_tky(o["c"]) == pd.Timestamp("2026-10-01")
    assert release.last_boj(o["a"]) == pd.Timestamp("2026-09-01")
    assert release.last_boj(o["b"]) == pd.Timestamp("2026-10-01")


def test_overlapping_caps_and_assumptions():
    # the 175円 cap (from 2026-12, announced 2026-10-29) overrides the open-ended 170円 one
    idx = pd.date_range("2026-11-01", "2027-01-01", freq="MS")
    cap = policy.monthly_value("cap", idx, asof="2026-12-05")
    assert cap.tolist() == [170, 175, 175]
    assert policy.monthly_value("cap", idx, asof="2026-10-01").tolist() == [170, 170, 170]
    txt = policy.assumptions(idx, asof="2026-12-05")
    gas = [t for t in txt if t.startswith("ガソリン")]
    assert len(gas) == 1 and "175円" in gas[0]
    # the levy holds its last rate when next fiscal year's is not announced yet
    may = pd.date_range("2027-04-01", "2027-06-01", freq="MS")
    assert policy.monthly_value("levy", may, asof="2026-12-05").tolist() == [4.18, 4.18, 4.18]
