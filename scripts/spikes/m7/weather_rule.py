"""M7 step 1: the live weather storage rule (plan §1, §6).

usage:
  uv run python scripts/spikes/m7/weather_rule.py fetch      # one snapshot of every site
  uv run python scripts/spikes/m7/weather_rule.py compare    # all snapshots so far

The live worker will store a GFS row from Open-Meteo's Previous Runs API only once its run is
usable under the frozen rule (``available_at = run_init + 6 h <= fetch time``). This spike asks
whether a row stored that way equals the same row fetched later (a day later, at least).

``fetch`` saves the raw responses (five sites, every frozen variable and offset, valid dates
two days back to two days ahead, UTC) under ``<data root>/interim/m7_spike/weather/<stamp>/``
with the time the request started. ``compare`` parses every snapshot with the frozen parser
and, per (site, offset, valid hour, variable):
  * **usable rows:** the value in the first snapshot where the row was usable against the same
    row in every later snapshot (equal, different, missing later);
  * **rows not yet usable** in a snapshot but carrying a value (the API's fill-in seen in
    planning): how many of those values differ from the first usable value fetched later.
Only counts and the largest absolute difference are printed: no forecast value.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gridcast.config import load_config
from gridcast.ingestion.open_meteo import OpenMeteoClient, OpenMeteoRequest
from gridcast.ingestion.weather import forecast_column, parse_forecasts

KEY = ["site_id", "offset_days", "valid_time"]


def snapshot_root() -> Path:
    cfg = load_config()
    return cfg.data_path(cfg.paths.interim_dir) / "m7_spike" / "weather"


def fetch() -> Path:
    cfg = load_config()
    w = cfg.weather
    today = dt.datetime.now(dt.UTC).date()
    start, end = today - dt.timedelta(days=2), today + dt.timedelta(days=2)
    hourly = tuple(forecast_column(v, k) for k in w.forecasts.offsets_days for v in w.variables)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out = snapshot_root() / stamp
    out.mkdir(parents=True, exist_ok=False)
    client = OpenMeteoClient(w.open_meteo, out / "_cache")
    try:
        for site_id, site in w.sites.items():
            req = OpenMeteoRequest(
                api="previous_runs",
                model=w.forecasts.model,
                site_id=site_id,
                latitude=site.latitude,
                longitude=site.longitude,
                hourly=hourly,
                start_date=start,
                end_date=end,
            )
            requested_at = dt.datetime.now(dt.UTC)
            resp = client.fetch(req, refresh=True)
            (out / f"{site_id}.json").write_text(
                json.dumps(
                    {
                        "requested_at": requested_at.isoformat(),
                        "params": req.params(),
                        "payload": resp.payload,
                    }
                )
            )
    finally:
        client.close()
    print(f"saved {out}")
    return out


def load_snapshot(path: Path) -> tuple[pd.DataFrame, pd.Timestamp]:
    cfg = load_config()
    w = cfg.weather
    frames, times = [], []
    for site_id in w.sites:
        blob = json.loads((path / f"{site_id}.json").read_text())
        times.append(pd.Timestamp(blob["requested_at"]))
        frames.append(
            parse_forecasts(
                blob["payload"],
                site_id,
                w.forecasts.model,
                w.variables,
                w.forecasts.offsets_days,
                pd.Timedelta(w.forecasts.run_every),
                pd.Timedelta(w.forecasts.publication_delay),
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    # The earliest request time of the snapshot is the conservative fetch time.
    return frame, min(times)


def compare() -> int:
    cfg = load_config()
    variables = list(cfg.weather.variables)
    paths = sorted(
        p for p in snapshot_root().iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if len(paths) < 2:
        print(f"{len(paths)} snapshot(s); need at least two")
        return 1
    snaps = [load_snapshot(p) for p in paths]
    print("snapshots:")
    for p, (_, t) in zip(paths, snaps, strict=True):
        print(f"  {p.name}  fetched {t:%Y-%m-%d %H:%M} UTC")

    long = []
    for i, (frame, fetched) in enumerate(snaps):
        part = frame.melt(
            id_vars=[*KEY, "run_init", "available_at"],
            value_vars=variables,
            var_name="variable",
            value_name="value",
        )
        part["snap"] = i
        part["usable"] = part["available_at"] <= fetched
        long.append(part)
    allrows = pd.concat(long, ignore_index=True)
    key = [*KEY, "variable"]

    usable = allrows[allrows["usable"] & allrows["value"].notna()]
    first = usable.sort_values("snap").groupby(key, as_index=False).first()
    first = first.rename(columns={"value": "first_value", "snap": "first_snap"})[
        [*key, "first_value", "first_snap"]
    ]

    # 1. usable rows: first usable value against every later snapshot
    later = allrows.merge(first, on=key)
    later = later[later["snap"] > later["first_snap"]]
    diff = (later["value"] - later["first_value"]).abs()
    later = later.assign(
        equal=later["value"].to_numpy() == later["first_value"].to_numpy(),
        missing=later["value"].isna(),
        absdiff=diff,
    )
    print("\n1. usable rows: first usable value vs each later snapshot")
    print(f"   keys first stored usable: {len(first):,}")
    by = later.groupby(["offset_days", "variable"])
    table = pd.DataFrame(
        {
            "comparisons": by.size(),
            "equal": by["equal"].sum(),
            "different": by.apply(lambda g: int((~g["equal"] & ~g["missing"]).sum())),
            "missing_later": by["missing"].sum(),
            "max_abs_diff": by["absdiff"].max(),
        }
    )
    print(table.to_string())
    tot_diff = int((~later["equal"] & ~later["missing"]).sum())
    print(
        f"   total: {len(later):,} comparisons, {tot_diff:,} different, "
        f"{int(later['missing'].sum()):,} missing later"
    )
    if tot_diff:
        d = later[~later["equal"] & ~later["missing"]]
        lag = d["first_snap"].map(lambda s: snaps[s][1]) - d["available_at"]
        print("   different rows by hours from available_at to the first usable fetch:")
        print((lag / pd.Timedelta(hours=1)).describe().to_string())

    # 2. rows not yet usable that carried a value: equal to the value stored later?
    early = allrows[~allrows["usable"] & allrows["value"].notna()].merge(first, on=key)
    early = early[early["snap"] < early["first_snap"]]
    early_equal = early["value"].to_numpy() == early["first_value"].to_numpy()
    print("\n2. values served before their run was usable vs the first usable value")
    print(
        f"   comparisons: {len(early):,}; equal: {int(early_equal.sum()):,}; "
        f"different: {int((~early_equal).sum()):,}"
    )
    if len(early):
        hours_early = (
            early["available_at"] - early["snap"].map(lambda s: snaps[s][1])
        ) / pd.Timedelta(hours=1)
        e = early.assign(hours_early=hours_early.to_numpy(), equal=early_equal)
        e["bucket"] = pd.cut(e["hours_early"], [0, 6, 12, 24, 48, np.inf])
        print(
            e.groupby("bucket", observed=True)["equal"]
            .agg(["size", "sum"])
            .rename(columns={"size": "comparisons", "sum": "equal"})
            .to_string()
        )

    # 3. per run that became usable while snapshotted: share of each snapshot's values equal
    #    to the newest snapshot's (all sites, variables and offsets of the run)
    newest = allrows[allrows["snap"] == len(snaps) - 1][[*key, "value"]].rename(
        columns={"value": "newest"}
    )
    both = allrows[allrows["snap"] < len(snaps) - 1].merge(newest, on=key)
    both = both[both["value"].notna() & both["newest"].notna()]
    first_t, last_t = snaps[0][1], snaps[-1][1]
    window = both["available_at"].between(first_t - pd.Timedelta(hours=12), last_t)
    both = both[window].assign(equal=lambda d: d["value"] == d["newest"])
    share = both.pivot_table(
        index="run_init", columns="snap", values="equal", aggfunc="mean"
    ).round(3)
    share.columns = [f"{snaps[c][1]:%d %H:%M}" for c in share.columns]
    share.index = [f"{r:%d %H}Z (usable {r + pd.Timedelta(hours=6):%d %H:%M})" for r in share.index]
    print(f"\n3. per run: share of values equal to the newest snapshot ({last_t:%d %H:%M})")
    print(share.to_string())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["fetch", "compare"])
    args = parser.parse_args()
    if args.mode == "fetch":
        fetch()
        return 0
    return compare()


if __name__ == "__main__":
    sys.exit(main())
