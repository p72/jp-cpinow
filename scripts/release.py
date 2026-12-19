"""Release calendar: what was public on a given date (pseudo-real-time cut).

Typical publication days (good enough to reproduce the information set):
  全国CPI          month m → around the 20th of m+1 (Friday)
  東京都区部CPI    month m → around the 26th of m (中旬速報, last Friday)
  日銀 輸入物価等  month m → around the 11th of m+1
  ドル円 月中平均  month m → 1st of m+1
  石油製品小売市況（週次） survey date d → d + 2 days (Wednesday)
"""
from __future__ import annotations

import os
import re

import pandas as pd

NAT_DAY, TKY_DAY, BOJ_DAY = 20, 26, 11


def _avail_month(asof, lag_months: int, day: int) -> pd.Timestamp:
    """Latest reference month published on `asof` for a (lag, day) rule."""
    a = pd.Timestamp(asof)
    m = a.to_period("M").to_timestamp()
    lag = lag_months + (1 if a.day < day else 0)
    return m - pd.offsets.MonthBegin(lag) if lag else m


# schedule.csv の行（公表日と対象月）で、固定日ルールより早い公表を拾う。
# 例: 2026-11 の全国CPIは 12/18(金) 公表だが、NAT_DAY=20 のルールだと 12/20 まで見えない。
_SCHED_ITEMS = {"nat": "全国CPI", "tky": "東京都区部CPI", "boj": "企業物価"}
_SCHED_CACHE: dict = {}


def _scheduled(kind: str) -> pd.Series:
    """Release time -> reference month, from scripts/schedule.csv rows for `kind`."""
    if kind in _SCHED_CACHE:
        return _SCHED_CACHE[kind]
    out = {}
    path = os.path.join(os.path.dirname(__file__), "schedule.csv")
    if os.path.exists(path):
        df = pd.read_csv(path, dtype=str).fillna("")
        for _, r in df.iterrows():
            if _SCHED_ITEMS[kind] not in r["items"]:
                continue
            mm = re.search(r"(\d{1,2})月分", r["month"])
            hm = re.search(r"(\d{1,2}):(\d{2})", r["display"])
            if not mm:
                continue
            d = pd.Timestamp(r["date"])
            t = d + pd.Timedelta(hours=int(hm.group(1)), minutes=int(hm.group(2))) if hm else d + pd.Timedelta(hours=9)
            m = int(mm.group(1))
            y = d.year if m <= d.month else d.year - 1
            out[t] = pd.Timestamp(y, m, 1)
    s = pd.Series(out, dtype="datetime64[ns]").sort_index()
    _SCHED_CACHE[kind] = s
    return s


def _with_schedule(kind: str, asof, rule: pd.Timestamp) -> pd.Timestamp:
    s = _scheduled(kind)
    s = s[s.index <= pd.Timestamp(asof)]
    return max(rule, s.max()) if len(s) else rule


def last_nat(asof) -> pd.Timestamp:
    return _with_schedule("nat", asof, _avail_month(asof, 1, NAT_DAY))


def last_tky(asof) -> pd.Timestamp:
    return _with_schedule("tky", asof, _avail_month(asof, 0, TKY_DAY))


def last_boj(asof) -> pd.Timestamp:
    return _with_schedule("boj", asof, _avail_month(asof, 1, BOJ_DAY))


def last_fx(asof) -> pd.Timestamp:
    return _avail_month(asof, 1, 1)


def origins(T: pd.Timestamp) -> dict:
    """Three nowcast points with the same latest national month T:
    a = right after national CPI(T), c = after Tokyo(T+1), b = after BOJ(T+1)."""
    T = pd.Timestamp(T)
    m1 = T + pd.offsets.MonthBegin(1)
    m2 = T + pd.offsets.MonthBegin(2)
    return {"a": m1 + pd.Timedelta(days=NAT_DAY),       # 21st of T+1
            "c": m1 + pd.Timedelta(days=TKY_DAY + 1),   # 28th of T+1
            "b": m2 + pd.Timedelta(days=BOJ_DAY)}       # 12th of T+2


def upcoming(asof, n: int = 8) -> pd.DataFrame:
    """Next releases after `asof` from scripts/schedule.csv (hand-maintained)."""
    path = os.path.join(os.path.dirname(__file__), "schedule.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str).fillna("")
    df["date"] = pd.to_datetime(df["date"])
    return df[df["date"] > pd.Timestamp(asof)].sort_values("date").head(n)
