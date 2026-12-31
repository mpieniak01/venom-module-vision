"""Inventory archived Rider evidence without inferring motion from an ACK."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import pairwise
from math import isfinite
from pathlib import Path

from venom_module_vision.mission_trace import _stats


def inventory(path: Path) -> dict:
    groups = defaultdict(list)
    sessions = set()
    states, completions = Counter(), Counter()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        counts = {
            table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in (
                "sessions",
                "samples",
                "automatic_runs",
                "automatic_events",
                "evidence",
            )
        }
        clocks = Counter()
        for (raw,) in db.execute("SELECT metadata FROM samples"):
            row = json.loads(raw)
            clocks["timestamped"] += int(row.get("source_timestamp") is not None)
            clocks["clock_bound_supplied"] += int(
                row.get("clock_sync_uncertainty_ms") is not None
            )
        for sid, raw in db.execute("SELECT session_id,body FROM evidence"):
            row = json.loads(raw)
            item = row.get("executor") or {}
            if row["kind"] != "executor" or item.get("arming_mode") != "journey":
                continue
            sessions.add(sid)
            ack = item.get("last_ack") or {}
            completions[ack.get("physical_completion") or "missing"] += 1
            states[
                {True: "moving", False: "stationary"}.get(item.get("moving"), "unknown")
            ] += 1
            stamp = row.get("received_mono")
            if (
                item.get("generation")
                and row.get("source_instance_id")
                and type(stamp) in (float, int)
                and isfinite(stamp)
                and stamp >= 0
            ):
                groups[sid, row["source_instance_id"], item["generation"]].append(stamp)
    gaps = [
        round(1000 * (b - a), 3)
        for group in groups.values()
        for a, b in pairwise(sorted(group))
    ]
    return dict(
        mode="offline",
        records=counts,
        sample_clock=dict(clocks),
        journey_executor=dict(
            sessions=len(sessions),
            groups=len(groups),
            snapshots=dict(states),
            last_ack_physical_completion=dict(completions),
            host_receipt_gap_ms=_stats(gaps).model_dump(),
        ),
        observed_motion=None,
        reason="independent_observation_required",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    print(json.dumps(inventory(parser.parse_args().registry), indent=2))
