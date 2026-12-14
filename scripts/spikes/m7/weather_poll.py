"""M7 step 1: when does the Previous Runs API switch to a new GFS run? (plan §1, §6)

usage:
  uv run python scripts/spikes/m7/weather_poll.py poll --until 2026-12-14T14:30 [--every 10]
  uv run python scripts/spikes/m7/weather_poll.py analyze

``weather_rule.py`` showed that at ``run_init + 6 h`` (the frozen publication delay) the API
still serves, for that run's valid hours, the values it fills in for unpublished runs. This
poller measures the real switch time: every ``--every`` minutes until ``--until`` (UTC) it
saves the Previous Runs response for Melbourne (every frozen variable and offset) and
Open-Meteo's metadata of the two GFS domains behind ``gfs_seamless`` (``ncep_gfs013``,
``ncep_gfs025``: ``last_run_initialisation_time``, ``last_run_availability_time``), under
``<data root>/interim/m7_spike/weather_poll/``.

``analyze`` takes the last poll as final and, per GFS run (frozen ``run_init``), variable and
offset, finds the first poll from which every value equals the final value and stays so. It
prints that time as hours after ``run_init``, beside the metadata's availability times. Runs
whose final value was fetched less than 3 hours after the switch are left out (not settled).
Only times and counts are printed: no forecast value.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

from gridcast.config import load_config
from gridcast.ingestion.weather import forecast_column, parse_forecasts

DOMAINS = ("ncep_gfs013", "ncep_gfs025")
META_URL = "https://api.open-meteo.com/data/{domain}/static/meta.json"
SITE = "melbourne"


def poll_root() -> Path:
    cfg = load_config()
    return cfg.data_path(cfg.paths.interim_dir) / "m7_spike" / "weather_poll"


def poll_once(client: httpx.Client) -> Path:
    cfg = load_config()
    w = cfg.weather
    site = w.sites[SITE]
    today = dt.datetime.now(dt.UTC).date()
    params = {
        "latitude": f"{site.latitude:.4f}",
        "longitude": f"{site.longitude:.4f}",
        "models": w.forecasts.model,
        "hourly": ",".join(
            forecast_column(v, k) for k in w.forecasts.offsets_days for v in w.variables
        ),
        "start_date": (today - dt.timedelta(days=2)).isoformat(),
        "end_date": (today + dt.timedelta(days=2)).isoformat(),
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    requested_at = dt.datetime.now(dt.UTC)
    resp = client.get(w.open_meteo.previous_runs_url, params=params)
    resp.raise_for_status()
    meta = {}
    for domain in DOMAINS:
        m = client.get(META_URL.format(domain=domain)).json()
        meta[domain] = {
            k: m.get(k)
            for k in (
                "last_run_initialisation_time",
                "last_run_availability_time",
                "last_run_modification_time",
            )
        }
    out = poll_root() / f"{requested_at:%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"requested_at": requested_at.isoformat(), "meta": meta, "payload": resp.json()}
    out.write_text(json.dumps(payload))
    return out


def poll(until: dt.datetime, every_min: int) -> int:
    cfg = load_config()
    with httpx.Client(
        headers={"User-Agent": cfg.weather.open_meteo.user_agent}, timeout=60
    ) as client:
        while dt.datetime.now(dt.UTC) < until:
            started = time.monotonic()
            try:
                path = poll_once(client)
                print(f"{dt.datetime.now(dt.UTC):%H:%M:%S} saved {path.name}", flush=True)
            except Exception as exc:  # keep polling through transient failures
                print(f"{dt.datetime.now(dt.UTC):%H:%M:%S} failed: {exc}", flush=True)
            time.sleep(max(0.0, every_min * 60 - (time.monotonic() - started)))
    return 0


def analyze() -> int:
    cfg = load_config()
    w = cfg.weather
    variables = list(w.variables)
    files = sorted(p for p in poll_root().glob("*.json") if not p.name.startswith("._"))
    if len(files) < 2:
        print("need at least two polls")
        return 1
    frames, meta_rows = [], []
    for i, f in enumerate(files):
        blob = json.loads(f.read_text())
        at = pd.Timestamp(blob["requested_at"])
        frame = parse_forecasts(
            blob["payload"],
            SITE,
            w.forecasts.model,
            w.variables,
            w.forecasts.offsets_days,
            pd.Timedelta(w.forecasts.run_every),
            pd.Timedelta(w.forecasts.publication_delay),
        )
        long = frame.melt(
            id_vars=["offset_days", "valid_time", "run_init"],
            value_vars=variables,
            var_name="variable",
            value_name="value",
        )
        long["poll"], long["at"] = i, at
        frames.append(long)
        for domain, m in blob["meta"].items():
            meta_rows.append(
                {
                    "domain": domain,
                    "run_init": pd.Timestamp(m["last_run_initialisation_time"], unit="s", tz="UTC"),
                    "available": pd.Timestamp(m["last_run_availability_time"], unit="s", tz="UTC"),
                }
            )
    allp = pd.concat(frames, ignore_index=True)
    last_at = allp["at"].max()
    key = ["offset_days", "valid_time", "variable"]
    final = allp[allp["poll"] == len(files) - 1][[*key, "value"]].rename(columns={"value": "final"})
    m = allp.merge(final, on=key)
    m["equal"] = (m["value"] == m["final"]) | (m["value"].isna() & m["final"].isna())
    # per (run, variable, offset): the first poll after which every later poll equals the final
    rows = []
    for (run, var, k), g in m.groupby(["run_init", "variable", "offset_days"]):
        per_poll = g.groupby("poll").agg(equal=("equal", "all"), at=("at", "first")).sort_index()
        bad = per_poll.index[~per_poll["equal"]]
        if len(bad) == 0:
            continue  # equal in every poll: switched before polling began
        after = per_poll.loc[per_poll.index > bad.max()]
        if after.empty:
            continue
        switched = after["at"].iloc[0]
        previous = per_poll.loc[bad.max(), "at"]
        if (last_at - switched) < pd.Timedelta(hours=3):
            continue
        rows.append(
            {
                "run_init": run,
                "variable": var,
                "offset": k,
                "last_old_h": (previous - run) / pd.Timedelta(hours=1),
                "first_new_h": (switched - run) / pd.Timedelta(hours=1),
            }
        )
    t = pd.DataFrame(rows)
    print(f"{len(files)} polls, {allp['at'].min():%m-%d %H:%M} → {last_at:%m-%d %H:%M} UTC")
    if t.empty:
        print("no run switched while polled")
        return 0
    t["run"] = t["run_init"].dt.strftime("%m-%d %HZ")
    summary = t.groupby(["run", "variable"]).agg(
        last_old_h=("last_old_h", "max"), first_new_h=("first_new_h", "max")
    )
    print("\nhours after run_init: last poll still old → first poll settled (both offsets)")
    print(summary.round(2).to_string())
    meta = (
        pd.DataFrame(meta_rows)
        .drop_duplicates()
        .assign(delay_h=lambda d: (d["available"] - d["run_init"]) / pd.Timedelta(hours=1))
    )
    meta["run"] = meta["run_init"].dt.strftime("%m-%d %HZ")
    print("\nmetadata: availability per domain and run (hours after run_init)")
    print(meta.pivot_table(index="run", columns="domain", values="delay_h").round(2).to_string())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("poll")
    p.add_argument("--until", required=True, help="UTC, e.g. 2026-12-14T14:30")
    p.add_argument("--every", type=int, default=10, help="minutes")
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.mode == "poll":
        until = dt.datetime.fromisoformat(args.until).replace(tzinfo=dt.UTC)
        return poll(until, args.every)
    return analyze()


if __name__ == "__main__":
    sys.exit(main())
