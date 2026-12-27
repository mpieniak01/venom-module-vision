import json

import pytest

from scripts import benchmark


def test_synthetic_round_robin(monkeypatch):
    packets = []

    def analyze(self, packet):
        packets.append(packet)
        return {"diagnostics": {"inference_ms": 1.0}}

    monkeypatch.setattr(benchmark.Pipeline, "analyze", analyze)
    results = benchmark.benchmark(4, frames=3, warmup=1, profile="hog")
    assert results["frames"] == 12
    assert len(packets) == 16
    assert not results["object_memory"]
    assert results["inference_p50_ms"] == results["inference_p95_ms"] == 1
    assert {packet.source_id for packet in packets} == set(list(benchmark.SOURCES)[:4])
    assert [packet.sequence for packet in packets] == [1] * 4 + [2] * 4 + [3] * 4 + [
        4
    ] * 4
    assert all(packet.profile == "hog" and packet.rgb is None for packet in packets)


def test_benchmark_actual_pipeline(capsys, monkeypatch):
    monkeypatch.setattr(benchmark.cv2, "setNumThreads", lambda threads: None)
    benchmark.main(["--frames", "2", "--object-memory"])
    output = json.loads(capsys.readouterr().out)
    assert output["device"] == "cpu"
    assert output["input"] == "synthetic"
    assert [result["sources"] for result in output["results"]] == [1, 4, 8]
    for result in output["results"]:
        assert result["object_memory"]
        assert result["frames"] == result["sources"] * 2
        assert result["fps"] >= result["fps_per_source"] > 0
        assert result["p95_ms"] >= result["p50_ms"] > 0
        assert result["process_peak_rss_mib"] > 0


@pytest.mark.parametrize("args", [(0, 1), (9, 1), (1, 0), (1, 1, "demo", -1)])
def test_bad_configuration(args):
    with pytest.raises(ValueError):
        benchmark.benchmark(*args)


def test_cli_validates_counts():
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["--frames", "0"])
    assert exc.value.code == 2
