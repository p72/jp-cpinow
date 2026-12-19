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


def test_release_calendar_uses_schedule():
    # 2026-11 の全国CPIは 12/18(金) 8:30 公表（schedule.csv）。固定日ルール（20日）より優先する
    assert release.last_nat(pd.Timestamp("2026-12-18 08:00")) == pd.Timestamp("2026-10-01")
    assert release.last_nat(pd.Timestamp("2026-12-18 09:00")) == pd.Timestamp("2026-11-01")
    # 東京都区部 12月分は 12/25(金)、日銀 11月分は 12/10(木)
    assert release.last_tky(pd.Timestamp("2026-12-25 12:00")) == pd.Timestamp("2026-12-01")
    assert release.last_boj(pd.Timestamp("2026-12-10 12:00")) == pd.Timestamp("2026-11-01")
    # 予定表の範囲外は従来どおり
    assert release.last_nat(pd.Timestamp("2025-03-19")) == pd.Timestamp("2025-01-01")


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
