"""The worker's retrain step (M7 plan §2.3; step 4: retrains as a child process).

Each tick, after the cycles: the next scheduled retrain that is due (its NEM date has come)
and not yet stored is started as a child process, ``gridcast live-retrain <day>``, once the
as-received ERA5 covers its date (the child checks the exact cutoff and refuses before it).
The worker keeps publishing meanwhile, with the previous quarter's models: a cycle is served
by the newest stored retrain at or before its issue time, so the new one takes over from the
first cycle after it is stored. A running child is polled at each tick; its output goes to
``live/logs/retrain_<day>.log`` under the data root.

A child that exits without storing the retrain (killed, refused) is started again no sooner
than ``RETRY`` later. A retrain stored with a failed check is not served
(:func:`gridcast.live.forecast.stored_retrains` takes successful runs only) and is not
started again: the alarm ``retrain_failed`` (step 5) reports it.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import pandas as pd
from sqlalchemy import Engine

from gridcast.config import AppConfig
from gridcast.evaluation.holdout import holdout_window
from gridcast.forecasting.origins import nem_midnight_utc
from gridcast.live.continuation import (
    era5_coverage,
    live_batches,
    retrain_label,
    scheduled_retrains,
)
from gridcast.logs import get_logger

log = get_logger(__name__)

RETRY = pd.Timedelta(hours=6)

Clock = Callable[[], pd.Timestamp]
Spawn = Callable[[list[str], IO[bytes]], "subprocess.Popen[bytes]"]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _spawn(argv: list[str], out: IO[bytes]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def gridcast_command() -> list[str]:
    """This environment's ``gridcast`` (the worker's own virtual environment)."""
    exe = Path(sys.executable).with_name("gridcast")
    return [str(exe)] if exe.exists() else [sys.executable, "-m", "gridcast.cli"]


def due_retrain(engine: Engine, cfg: AppConfig, region_id: str, now: pd.Timestamp) -> str | None:
    """The earliest scheduled retrain after the holdout's last whose NEM date has come and
    that is not stored (whatever its checks gave)."""
    stored = {str(r["config"].get("retrain")) for r in live_batches(engine, region_id)}
    last_holdout = holdout_window(cfg).retrains[-1]
    for t in scheduled_retrains(cfg, now + pd.Timedelta(microseconds=1)):
        label = retrain_label(t)
        if t > last_holdout and label not in stored:
            return label
    return None


class Retrainer:
    """Starts and polls the scheduled retrains of one region."""

    def __init__(
        self,
        engine: Engine,
        cfg: AppConfig,
        region_id: str,
        clock: Clock = _now,
        spawn: Spawn = _spawn,
        name: str = "retrain",
    ) -> None:
        self.engine, self.cfg, self.region_id, self.name = engine, cfg, region_id, name
        self.clock, self.spawn = clock, spawn
        self.child: subprocess.Popen[bytes] | None = None
        self.day: str | None = None
        self.started: pd.Timestamp | None = None
        self.ended: dict[str, pd.Timestamp] = {}  # day -> when a child ended without storing it
        self._log: IO[bytes] | None = None

    def log_path(self, day: str) -> Path:
        return self.cfg.data_root() / "live" / "logs" / f"retrain_{day}.log"

    def run(self) -> dict[str, Any]:
        now = self.clock()
        if self.child is not None:
            code = self.child.poll()
            if code is None:
                return {"running": self.day, "pid": self.child.pid, "since": str(self.started)}
            day = self.day
            self._close()
            stored = due_retrain(self.engine, self.cfg, self.region_id, now) != day
            if not stored:
                self.ended[str(day)] = now
            log.info("live.retrain.ended", day=day, exit=code, stored=stored)
            if code != 0 and not stored:
                raise RuntimeError(f"the {day} retrain exited with {code} without storing it")
            return {"ended": day, "exit": code, "stored": stored}
        day = due_retrain(self.engine, self.cfg, self.region_id, now)
        if day is None:
            return {"due": None}
        if day in self.ended and now - self.ended[day] < RETRY:
            return {"due": day, "retry_after": str(self.ended[day] + RETRY)}
        era5 = era5_coverage(self.engine, self.cfg, nem_midnight_utc(day))
        if not era5["passed"]:
            return {"due": day, "waiting_for_era5": era5}
        path = self.log_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._log = path.open("ab")
        argv = [*gridcast_command(), "live-retrain", day, "--region", self.region_id]
        self.child = self.spawn(argv, self._log)
        self.day, self.started = day, now
        log.info("live.retrain.started", day=day, pid=self.child.pid, log=str(path))
        return {"started": day, "pid": self.child.pid, "log": str(path)}

    def _close(self) -> None:
        if self._log is not None:
            self._log.close()
        self.child, self.day, self.started, self._log = None, None, None, None
