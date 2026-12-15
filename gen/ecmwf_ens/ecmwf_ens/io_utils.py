#!/usr/bin/env python3
"""
Atomic JSON writing, advisory POSIX file locks, stale temp cleanup,
and UTC cycle timestamp parsing for ECMWF IFS-ENS pipelines.
"""

from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator


def parse_utc_cycle(date_str: str, cycle_str: str) -> dt.datetime:
    if len(date_str) != 8 or not date_str.isdigit():
        raise ValueError(f"Expected YYYYMMDD date string, got '{date_str}'")
    cyc = cycle_str.strip().zfill(2)
    if cyc not in ("00", "06", "12", "18"):
        raise ValueError(f"Expected cycle 00/06/12/18, got '{cycle_str}'")
    return dt.datetime.strptime(f"{date_str}{cyc}", "%Y%m%d%H")


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False))


@contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Advisory POSIX file lock serializing multi-process manifest updates cleanly."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def clean_stale_tmp_files(out_root: Path, max_age_sec: float = 900.0) -> int:
    if not out_root.exists():
        return 0
    now = time.time()
    removed = 0
    for p in out_root.rglob("*.tmp.*"):
        try:
            if p.is_file() and (now - p.stat().st_mtime) > max_age_sec:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed
