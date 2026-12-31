import json
import sqlite3
from contextlib import closing

import pytest

from scripts.mission_archive import inventory


def test_read_only_unaligned_archive(tmp_path):
    p = tmp_path / "archive.db"
    with pytest.raises(sqlite3.OperationalError):
        inventory(p)
    assert not p.exists()
    with closing(sqlite3.connect(p)) as db, db:
        db.executescript("""
        CREATE TABLE sessions(id);
        CREATE TABLE samples(metadata);
        INSERT INTO samples VALUES ('{"source_timestamp":1}');
        CREATE TABLE automatic_runs(id);
        CREATE TABLE automatic_events(id);
        CREATE TABLE evidence(session_id,body);
        """)
        for t, gen in [(1, "a"), (1.05, "a"), (12, "b")]:
            row = dict(
                kind="executor",
                source_instance_id="unit",
                received_mono=t,
                executor=dict(arming_mode="journey", moving=True, generation=gen),
            )
            db.execute("INSERT INTO evidence VALUES ('session', ?)", (json.dumps(row),))
        db.execute("""INSERT INTO evidence VALUES ('session','{"kind":"imu"}')""")
    before = p.read_bytes()
    result = inventory(p)
    assert before == p.read_bytes()
    assert result["sample_clock"] == dict(timestamped=1, clock_bound_supplied=0)
    assert result["observed_motion"] is None
    data = result["journey_executor"]
    assert data["snapshots"] == dict(moving=3)
    assert data["host_receipt_gap_ms"]["maximum"] == 50
    assert data["host_receipt_gap_ms"]["count"] == 1
