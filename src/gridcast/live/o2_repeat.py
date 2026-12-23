"""O2 repeated on isolated copies (M7 plan §1, "Decided in step 6").

O2 ran once, on macOS 27.2.1, and its results are the live model batch. After a change of the
environment (macOS, Homebrew's OpenMP library, the Python packages) the same exact-match
checks must be repeated without touching that batch. ``gridcast o2-repeat``:

1. copies the main database twice, without the served rows and AEMO's forecasts, which no
   check reads, and the folders the checks read into a data root of its own;
2. deletes from the copies what O2 stored, so its two commands run again, unchanged:
   ``live-continuity`` (C and QR, against ``holdout_main`` and run 92) on one copy and
   ``live-continuity-streams`` (CQR and v2, against runs 86, 97, 106 and 108) on the other;
3. compares the three CQR states the repeat saved with the live batch's, array for array;
4. checks that the live batch's rows and files are what they were before;
5. stores the checks with the environment they ran in under ``live/o2_repeat/``.

The copies are dropped after a pass and kept after a failure.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import URL, Engine, create_engine, make_url, text

from gridcast.config import PROJECT_ROOT, AppConfig, get_settings
from gridcast.live.continuation import LIVE_SET
from gridcast.live.streams import CQR_NAME, V2_NAME
from gridcast.logs import get_logger

log = get_logger(__name__)

PREFIX = "gridcast_o2repeat"  # every database this module creates or drops
CONTAINER = "gridcast-db"
FOLDERS = ("backtests", "intervals", "anomalies", "models")  # what the checks read
WITHOUT_ROWS = ("forecasts", "forecast_intervals", "aemo_demand_forecasts", "aemo_demand_poe")
COMMANDS = {"models": "live-continuity", "streams": "live-continuity-streams"}
STREAMS = (CQR_NAME, V2_NAME)
POINT_EVENT = "live.continuity.point"  # logged once C's refit has been compared
SKIP = shutil.ignore_patterns("._*", ".DS_Store")


class RepeatRefused(RuntimeError):
    """A precondition does not hold; nothing was run."""


# --------------------------------------------------------------------------- the environment


def _out(*args: str) -> str:
    done = subprocess.run(args, capture_output=True, text=True, check=False)
    return done.stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment() -> dict[str, Any]:
    """What could change the outputs' last bits without a change of the code."""
    import lightgbm
    import sklearn.ensemble  # noqa: F401  (loads its OpenMP library)
    from threadpoolctl import threadpool_info

    packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    return {
        "macos": _out("sw_vers", "-productVersion"),
        "macos_build": _out("sw_vers", "-buildVersion"),
        "macos_extra": _out("sw_vers", "-productVersionExtra"),  # a background security update
        "kernel": _out("uname", "-rv"),
        "machine": _out("sysctl", "-n", "hw.model"),
        "python": sys.version,
        "uv_lock_sha256": _sha256(PROJECT_ROOT / "uv.lock"),
        "lightgbm": lightgbm.__version__,
        "packages": dict(sorted(packages.items())),
        "native_threads": [
            {
                "library": str(Path(lib["filepath"]).resolve()),
                "sha256": _sha256(Path(lib["filepath"])),
                "threads": lib["num_threads"],
            }
            for lib in threadpool_info()
        ],
    }


# --------------------------------------------------------------------------- the copies


def _own(name: str) -> str:
    if not name.startswith(f"{PREFIX}_"):
        raise RepeatRefused(f"{name} is not one of this command's databases")
    return name


def copy_databases(main: URL, names: Mapping[str, str]) -> None:
    """The main database (read by ``pg_dump``) into one new database per job."""
    first, *others = [_own(n) for n in names.values()]
    admin = create_engine(main.set(database="postgres"), isolation_level="AUTOCOMMIT")
    without = " ".join(f"--exclude-table-data={t}" for t in WITHOUT_ROWS)
    script = (
        f'set -o pipefail; pg_dump -U "$POSTGRES_USER" -d "{main.database}" -Fc -Z0 {without}'
        f' | pg_restore -U "$POSTGRES_USER" -d "{first}" --exit-on-error'
    )
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{first}"'))
            subprocess.run(["docker", "exec", CONTAINER, "bash", "-c", script], check=True)
            for name in others:
                conn.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{first}"'))
    finally:
        admin.dispose()


def drop_databases(main: URL, names: Sequence[str]) -> None:
    names = [_own(n) for n in names]  # all checked before the first is dropped
    admin = create_engine(main.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            for name in names:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


def forget_o2(url: URL, only: Sequence[str] | None) -> int:
    """Delete O2's rows from a copy: the whole live batch, or the models named."""
    _own(str(url.database))
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            done = conn.execute(
                text(
                    "DELETE FROM model_runs WHERE config->>'evaluation_set' = :s "
                    "AND (CAST(:only AS text[]) IS NULL OR model_name = ANY(:only))"
                ),
                {"s": LIVE_SET, "only": list(only) if only is not None else None},
            )
            return int(done.rowcount)
    finally:
        engine.dispose()


def copy_folders(source: Path, target: Path) -> None:
    target.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=len(FOLDERS)) as pool:
        for done in [
            pool.submit(shutil.copytree, source / f, target / f, ignore=SKIP) for f in FOLDERS
        ]:
            done.result()


# --------------------------------------------------------------------------- the live batch


def live_batch_state(engine: Engine, data_root: Path) -> dict[str, Any]:
    """The live model batch as stored: a digest of its rows and of each of its files."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT run_id, batch_id::text AS batch, md5(m::text) AS digest "
                "FROM model_runs m WHERE config->>'evaluation_set' = :s ORDER BY run_id"
            ),
            {"s": LIVE_SET},
        ).all()
    batches = {r.batch for r in rows}
    if len(batches) != 1:
        raise RepeatRefused(f"{len(batches)} live model batches are stored, expected one")
    batch = batches.pop()
    folder = data_root / "models" / batch
    files = {
        str(p.relative_to(folder)): _sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    }
    return {"batch": batch, "rows": {r.run_id: r.digest for r in rows}, "files": files}


def same_state(a: Path, b: Path) -> list[str]:
    """The arrays that differ between two saved CQR states (NaN equals NaN)."""
    with np.load(a) as x, np.load(b) as y:
        if set(x.files) != set(y.files):
            return ["the files hold other arrays"]
        out = []
        for k in x.files:
            u, v = x[k], y[k]
            nan = u.dtype.kind == "f"
            if u.dtype != v.dtype or not np.array_equal(u, v, equal_nan=nan):
                out.append(k)
        return out


# --------------------------------------------------------------------------- the run


def _stop_at_point(line: str) -> dict[str, Any] | None:
    """C's comparison, if this log line reports it."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if not isinstance(event, dict) or event.get("event") != POINT_EVENT:
        return None
    return {"passed": event.get("passed") is True, "mismatches": event.get("mismatches", [])}


def run_command(
    command: str, url: URL, data_root: Path, log_path: Path, point_only: bool = False
) -> tuple[int | None, dict[str, Any] | None]:
    """One O2 command on a copy. ``point_only`` stops it once C's refit is compared, before
    the QR fits; its exit code is then None."""
    _own(str(url.database))
    env = os.environ | {
        "GRIDCAST_DATABASE_URL": url.render_as_string(hide_password=False),
        "GRIDCAST_DATA_ROOT": str(data_root),
        "GRIDCAST_LOG_FORMAT": "json",
        "PYTHONUNBUFFERED": "1",
    }
    gridcast = Path(sys.executable).with_name("gridcast")
    with (
        log_path.open("w") as out,
        subprocess.Popen(
            [str(gridcast), command],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc,
    ):
        assert proc.stdout is not None
        for line in proc.stdout:
            out.write(line)
            out.flush()
            point = _stop_at_point(line) if point_only else None
            if point is not None:
                proc.terminate()
                proc.wait()
                return None, point
        return proc.wait(), None


def stored_checks(url: URL, names: Sequence[str] | None) -> dict[str, dict[str, Any]]:
    """The checks an O2 command stored in its copy, by model."""
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT model_name, status, config->'checks' AS checks FROM model_runs "
                    "WHERE config->>'evaluation_set' = :s ORDER BY run_id"
                ),
                {"s": LIVE_SET},
            ).all()
    finally:
        engine.dispose()
    return {
        r.model_name: {"status": r.status, "checks": r.checks}
        for r in rows
        if names is None or r.model_name in names
    }


def _models_pass(job: Mapping[str, Any], expected: Sequence[str]) -> bool:
    """The command succeeded and stored each expected model with every check passed."""
    models = job.get("models", {})
    return (
        job["exit_code"] == 0
        and set(models) == set(expected)
        and all(
            m["status"] == "success"
            and bool(m["checks"])
            and all(c["passed"] for c in m["checks"].values())
            for m in models.values()
        )
    )


def verdict(jobs: Mapping[str, Mapping[str, Any]], states: Mapping[str, list[str]]) -> bool:
    """Every check of both commands passed (C's alone where QR was left out), and the three
    CQR states equal the live batch's."""
    point = jobs["models"].get("point_only")
    fits = (
        point["passed"] is True
        if point is not None
        else _models_pass(jobs["models"], ("lgbm_C", "qr_lgbm_C"))
    )
    same = len(states) == 3 and not any(states.values())
    return fits and _models_pass(jobs["streams"], STREAMS) and same


def run_repeat(
    engine: Engine,
    cfg: AppConfig,
    work: Path,
    sha: str,
    *,
    point_only: bool = False,
    together: bool = False,
) -> dict[str, Any]:
    """The repeat; its record says whether it passed. ``work`` must not exist yet."""
    t0 = time.perf_counter()
    main = make_url(get_settings().database_url)
    root = cfg.data_root()
    if work.exists():
        raise RepeatRefused(f"{work} exists already")
    free = shutil.disk_usage("/").free / 1e9
    need = float(cfg.live.monitor.disk_free_gb.system)
    if free < need:
        raise RepeatRefused(f"{free:.0f} GB free on the system disk, under {need:.0f} GB")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    names = {job: _own(f"{PREFIX}_{job}") for job in COMMANDS}
    before = live_batch_state(engine, root)
    drop_databases(main, list(names.values()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        copies = [
            pool.submit(copy_databases, main, names),
            pool.submit(copy_folders, root, work / "data"),
        ]
        for c in copies:
            c.result()
    urls = {job: main.set(database=name) for job, name in names.items()}
    forgotten = {
        "models": forget_o2(urls["models"], None),
        "streams": forget_o2(urls["streams"], STREAMS),
    }
    setup_seconds = round(time.perf_counter() - t0, 1)
    log.info("live.o2_repeat.copied", seconds=setup_seconds, rows_forgotten=forgotten)

    def job(name: str) -> dict[str, Any]:
        t = time.perf_counter()
        log_path = work / f"{COMMANDS[name]}.log"
        code, point = run_command(
            COMMANDS[name],
            urls[name],
            work / "data",
            log_path,
            point_only=point_only and name == "models",
        )
        out: dict[str, Any] = {"command": COMMANDS[name], "exit_code": code}
        if point is not None:
            out["point_only"] = point
        else:
            out["models"] = stored_checks(urls[name], STREAMS if name == "streams" else None)
        out["seconds"] = round(time.perf_counter() - t, 1)
        log.info("live.o2_repeat.job", job=name, exit_code=code, seconds=out["seconds"])
        return out

    with ThreadPoolExecutor(max_workers=2 if together else 1) as pool:
        futures = {name: pool.submit(job, name) for name in ("streams", "models")}
        jobs = {name: f.result() for name, f in futures.items()}
    folder = Path("models") / before["batch"] / CQR_NAME
    states = {
        p.name: same_state(p, work / "data" / folder / p.name)
        for p in sorted((root / folder).glob("state_*.npz"))
    }
    untouched = live_batch_state(engine, root) == before
    passed = untouched and verdict(jobs, states)
    if passed:
        drop_databases(main, list(names.values()))
        shutil.rmtree(work / "data")
    return {
        "started": stamp,
        "commit": sha,
        "scope": "C, CQR and v2 (QR not refitted)" if point_only else "C, QR, CQR and v2",
        "passed": passed,
        "live_batch": before["batch"],
        "live_batch_untouched": untouched,
        "cqr_states_differing": states,
        "jobs": jobs,
        "together": together,
        "setup_seconds": setup_seconds,
        "seconds": round(time.perf_counter() - t0, 1),
        "environment": environment(),
    }


__all__ = ["RepeatRefused", "environment", "run_repeat"]
