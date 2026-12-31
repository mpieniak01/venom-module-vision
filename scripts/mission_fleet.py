"""Advance one offline coordination event in a local replay database."""

import argparse
import sqlite3
import sys
from pathlib import Path

from venom_module_vision.mission_coordination import FleetEvent, coordinate, read_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    path = args.database
    if args.status:
        try:
            print(read_state(path).model_dump_json(indent=2))
        except (sqlite3.Error, ValueError):
            parser.error("ledger unavailable")
        return
    body = sys.stdin.buffer.read(65537)
    if len(body) > 65536:
        parser.error("event too large")
    try:
        event = FleetEvent.model_validate_json(body)
    except ValueError:
        parser.error("invalid fleet event")
    try:
        state = coordinate(path, event)
    except sqlite3.Error:
        parser.error("ledger unavailable")
    except ValueError as exc:
        parser.error(str(exc) if type(exc) is ValueError else "invalid ledger")
    print(state.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
