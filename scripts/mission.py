"""Run an offline mission calculation from one JSON document on stdin."""

import argparse
import sys

from venom_module_vision.mission import Dispatch, Mission, allocate, preview
from venom_module_vision.mission_compare import CompareRequest, compare
from venom_module_vision.mission_benchmark import BenchmarkRequest, benchmark
from venom_module_vision.mission_explore import ExploreRequest, explore
from venom_module_vision.mission_motion import MotionRequest, simulate_motion
from venom_module_vision.mission_stop import StopRequest, audit_stop
from venom_module_vision.mission_patch import PatchRequest, project_patch
from venom_module_vision.mission_pose import PoseRequest, estimate_pose
from venom_module_vision.mission_replay import ReplayRequest, replay
from venom_module_vision.mission_trace import TraceRequest, analyze_trace
from venom_module_vision.sources import MAX_BODY

OPERATIONS = {
    "stop": (StopRequest, audit_stop),
    "motion": (MotionRequest, simulate_motion),
    "explore": (ExploreRequest, explore),
    "benchmark": (BenchmarkRequest, benchmark),
    "preview": (Mission, preview),
    "pose": (PoseRequest, estimate_pose),
    "patch": (PatchRequest, project_patch),
    "compare": (CompareRequest, compare),
    "replay": (ReplayRequest, replay),
    "trace": (TraceRequest, analyze_trace),
    "dispatch": (Dispatch, allocate),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=OPERATIONS)
    operation = parser.parse_args().operation
    model, calculate = OPERATIONS[operation]
    limit = 65536 if operation == "dispatch" else MAX_BODY
    body = sys.stdin.buffer.read(limit + 1)
    if len(body) > limit:
        parser.error("JSON input exceeds the size limit")
    try:
        result = calculate(model.model_validate_json(body))
    except ValueError:
        parser.error("invalid or unqualified mission data")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
