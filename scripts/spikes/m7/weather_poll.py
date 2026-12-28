"""M7 step 1: when does the Previous Runs API switch to a new GFS run? (plan §1, §6)

usage:
  uv run python scripts/spikes/m7/weather_poll.py poll --until 2026-12-14T14:30 [--every 10]
  uv run python scripts/spikes/m7/weather_poll.py analyze
  (step 6's third poll: add --folder weather_poll_3 before the mode)

``weather_rule.py`` showed that at ``run_init + 6 h`` (the frozen publication delay) the API
still serves, for that run's valid hours, the values it fills in for unpublished runs. This
poller measures the real switch time: every ``--every`` minutes until ``--until`` (UTC) it
saves the Previous Runs response for Melbourne (every frozen variable and offset) and
Open-Meteo's metadata of the two GFS domains behind ``gfs_seamless`` (``ncep_gfs013``,
``ncep_gfs025``: ``last_run_initialisation_time``, ``last_run_availability_time``), under
``<data root>/interim/m7_spike/weather_poll/``.

``analyze`` lists, per GFS run (frozen ``run_init``), the polls at which its values changed
from the poll before (share of its values changed). Before a run is published, its values are
a fill-in that follows the newest published run, so they change whenever an earlier run
switches; the run's **own** switch is the first change from 3 h after ``run_init`` that the
previous run's values do not share. Beside it: the later changes and the hours polled after
the switch, and the first poll whose metadata showed the run, per domain. The metadata's own
``last_run_availability_time`` is printed against that first sighting, and candidate storage
rules (fixed delays, both domains' metadata plus a wait) are checked on the runs whose switch
was timed to one poll. Only times, shares and counts are printed: no forecast value.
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
# No GFS run is published this soon after its initialisation (the earliest switch seen: 5.84 h).
# A change before it is an earlier run's, also when that run's own hours did not change with it
# (an earlier run published in two parts, 2026-12-25 12Z).
EARLIEST_SWITCH = pd.Timedelta(hours=3)


STEP1_FOLDER = "weather_poll"  # step 1's two polls


def poll_root(folder: str = STEP1_FOLDER) -> Path:
    cfg = load_config()
    return cfg.data_path(cfg.paths.interim_dir) / "m7_spike" / folder


def poll_once(client: httpx.Client, folder: str) -> Path:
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
    out = poll_root(folder) / f"{requested_at:%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"requested_at": requested_at.isoformat(), "meta": meta, "payload": resp.json()}
    out.write_text(json.dumps(payload))
    return out


def poll(until: dt.datetime, every_min: int, folder: str) -> int:
    cfg = load_config()
    with httpx.Client(
        headers={"User-Agent": cfg.weather.open_meteo.user_agent}, timeout=60
    ) as client:
        while dt.datetime.now(dt.UTC) < until:
            started = time.monotonic()
            try:
                path = poll_once(client, folder)
                print(f"{dt.datetime.now(dt.UTC):%H:%M:%S} saved {path.name}", flush=True)
            except Exception as exc:  # keep polling through transient failures
                print(f"{dt.datetime.now(dt.UTC):%H:%M:%S} failed: {exc}", flush=True)
            time.sleep(max(0.0, every_min * 60 - (time.monotonic() - started)))
    return 0


def analyze(folder: str) -> int:
    cfg = load_config()
    w = cfg.weather
    variables = list(w.variables)
    files = sorted(p for p in poll_root(folder).glob("*.json") if not p.name.startswith("._"))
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
                    "poll": i,
                    "at": at,
                    "domain": domain,
                    "run_init": pd.Timestamp(m["last_run_initialisation_time"], unit="s", tz="UTC"),
                    "claimed": pd.Timestamp(m["last_run_availability_time"], unit="s", tz="UTC"),
                }
            )
    allp = pd.concat(frames, ignore_index=True)
    meta = pd.DataFrame(meta_rows)
    at_of = allp.groupby("poll")["at"].first()
    first_at, last_at = at_of.iloc[0], at_of.iloc[-1]
    print(f"{len(files)} polls, {first_at:%m-%d %H:%M} → {last_at:%m-%d %H:%M} UTC")

    # 1. a value "changes" at poll i if it differs from the same key's value at poll i - 1
    key = ["offset_days", "valid_time", "variable"]
    allp = allp.sort_values([*key, "poll"])
    g = allp.groupby(key)
    prev, prev_poll = g["value"].shift(), g["poll"].shift()
    allp = allp[prev_poll == allp["poll"] - 1].assign(prev=prev)
    same = (allp["value"] == allp["prev"]) | (allp["value"].isna() & allp["prev"].isna())
    allp["changed"] = ~same
    share = allp.groupby(["run_init", "poll"])["changed"].mean().rename("share").reset_index()
    changes = share[share["share"] > 0]
    changed_at = set(zip(changes["run_init"], changes["poll"], strict=True))

    # 2. per run: its own switch is the first change from 3 h after run_init that the previous
    # run's values do not share. A run's values before it is published are a fill-in that
    # follows the newest published run, so they change whenever an earlier run switches.
    step = pd.Timedelta(w.forecasts.run_every)
    hours = pd.Timedelta(hours=1)
    runs = sorted(r for r in share["run_init"].unique() if first_at - 2 * step <= r <= last_at)
    rows = []
    print("\nper run: polls at which its values changed (hours after run_init, share changed)")
    for run in runs:
        c = changes[changes["run_init"] == run]
        notes, switch = [], None
        for p, s in zip(c["poll"], c["share"], strict=True):
            h = (at_of[p] - run) / hours
            own = at_of[p] >= run + EARLIEST_SWITCH and (run - step, p) not in changed_at
            if own and switch is None:
                switch = p
            notes.append(f"+{h:.2f} h {s:.2f}{' (own)' if own else ''}")
        print(f"  {run:%m-%d %HZ}: " + ("; ".join(notes) or "no change while polled"))
        row: dict[str, object] = {"run": f"{run:%m-%d %HZ}"}
        if switch is not None:
            row["last_old_h"] = (at_of[switch - 1] - run) / hours
            row["first_new_h"] = (at_of[switch] - run) / hours
            row["changes_after"] = int((c["poll"] > switch).sum())
            row["settled_h"] = (at_of[c["poll"].max()] - run) / hours  # its last change
            row["polled_after_h"] = (last_at - at_of[switch]) / hours
        first_polls = []
        for domain in DOMAINS:
            seen = meta[(meta["domain"] == domain) & (meta["run_init"] >= run)]
            if not seen.empty:
                row[f"{domain}_seen_h"] = (seen["at"].min() - run) / hours
                first_polls.append(int(seen["poll"].min()))
        if len(first_polls) == len(DOMAINS) and max(first_polls) > 0:
            # the poll before both domains listed the run: the earliest the listing can be
            row["both_unseen_last_h"] = (at_of[max(first_polls) - 1] - run) / hours
        rows.append(row)
    t = pd.DataFrame(rows).set_index("run")
    seen_cols = [f"{d}_seen_h" for d in DOMAINS]
    t["both_seen_h"] = t[seen_cols].max(axis=1, skipna=False)
    if "first_new_h" in t:
        t["both_seen_minus_switch_h"] = t["both_seen_h"] - t["first_new_h"]
    print("\nper run (hours after run_init): last poll with the old values, first with the run's")
    print("own values, later changes and hours polled after the switch; first poll whose")
    print("metadata showed the run, per domain and for both")
    print(t.drop(columns="both_unseen_last_h", errors="ignore").round(2).to_string())

    # 3. candidate storage rules, on the runs whose switch was timed to one poll. A rule is
    # safe for a run if, even at its earliest, the API had made its last change; it stores the
    # fill-in if a poll saw the rule allow storing while the API still served the old values;
    # otherwise the order fell inside one poll interval (unknown). For the metadata rules the
    # listing came after the poll before both domains listed the run, and by the poll that saw it.
    if {"first_new_h", "both_unseen_last_h"} <= set(t.columns):
        timed = t[(t["first_new_h"] - t["last_old_h"]) <= 11 / 60].dropna(
            subset=["both_seen_h", "both_unseen_last_h"]
        )
        rules = {
            "fixed 6 h (frozen)": (None, 6.0, 0.0),
            "fixed 8 h": (None, 8.0, 0.0),
            "fixed 9 h": (None, 9.0, 0.0),
            "both metadata": ("meta", 0.0, 0.0),
            "both metadata + 20 min": ("meta", 1 / 3, 0.0),
            "both metadata + 30 min": ("meta", 0.5, 0.0),
            "both metadata + 30 min, at least 9 h": ("meta", 0.5, 9.0),
        }
        eps = 1e-9
        out = []
        for name, (kind, x, least) in rules.items():
            if kind is None:
                early = late = pd.Series(x, index=timed.index)
            else:
                early = (timed["both_unseen_last_h"] + x).clip(lower=least)
                late = (timed["both_seen_h"] + x).clip(lower=least)
            safe = early >= timed["settled_h"] - eps
            fill_in = late <= timed["last_old_h"] + eps
            out.append(
                {
                    "rule": name,
                    "safe": int(safe.sum()),
                    "unknown": int((~safe & ~fill_in).sum()),
                    "fill_in_seen": int(fill_in.sum()),
                    "median_h": late.median(),
                    "max_h": late.max(),
                }
            )
        print(f"\ncandidate rules on the {len(timed)} runs timed to one poll: safe / unknown /")
        print("fill-in seen; median and max hours after run_init at which a poll saw the rule")
        sw = timed["first_new_h"]
        print(f"allow storing (the switch, by first poll: median {sw.median():.2f} h,")
        print(f"range {sw.min():.2f}-{sw.max():.2f} h)")
        print(pd.DataFrame(out).set_index("rule").round(2).to_string())

    # 4. the metadata's own availability claim, against when a poll first saw the run
    claimed = (
        meta.groupby(["domain", "run_init"])
        .agg(claimed=("claimed", "first"), seen=("at", "min"))
        .reset_index()
    )
    claimed = claimed[claimed["run_init"] >= first_at - 2 * step]
    claimed["run"] = claimed["run_init"].dt.strftime("%m-%d %HZ")
    claimed["claimed_h"] = (claimed["claimed"] - claimed["run_init"]) / hours
    claimed["first_seen_h"] = (claimed["seen"] - claimed["run_init"]) / hours
    print("\nmetadata: last_run_availability_time vs the first poll that saw the run (hours)")
    print(
        claimed.pivot_table(index="run", columns="domain", values=["claimed_h", "first_seen_h"])
        .round(2)
        .to_string()
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--folder", default=STEP1_FOLDER, help="under <data root>/interim/m7_spike/"
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("poll")
    p.add_argument("--until", required=True, help="UTC, e.g. 2026-12-14T14:30")
    p.add_argument("--every", type=int, default=10, help="minutes")
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.mode == "poll":
        until = dt.datetime.fromisoformat(args.until).replace(tzinfo=dt.UTC)
        return poll(until, args.every, args.folder)
    return analyze(args.folder)


if __name__ == "__main__":
    sys.exit(main())
