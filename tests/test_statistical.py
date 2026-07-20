from __future__ import annotations

import json
from pathlib import Path

from osu_ai_detector.parser import parse_beatmap
from osu_ai_detector.statistical import analyze_statistical


def test_statistical_high_requires_two_windows(tmp_path: Path) -> None:
    objects = [f"{100 + i % 19},{90 + i % 17},{1000 + i * 100},1,0,0:0:0:0:" for i in range(60)]
    chart = "\n".join([
        "osu file format v14", "[General]", "Mode:0", "[Metadata]", "Title:test",
        "Artist:test", "Creator:test", "Version:test", "[Difficulty]", "SliderMultiplier:1.4",
        "[TimingPoints]", "0,500,4,2,1,70,1,0", "[HitObjects]", *objects, "",
    ])
    map_path = tmp_path / "map.osu"
    map_path.write_text(chart, encoding="utf-8")
    model = {
        "model_id": "gate-test", "scope": "test", "window_ms": 16_000, "stride_ms": 8_000,
        "min_objects": 12, "min_high_windows": 2,
        "numeric": {"feature_names": [], "mean": [], "scale": [], "weights": [], "intercept": 0.0},
        "sequence": {"dimensions": 8, "weights": [0.0] * 8, "intercept": 0.0},
        "thresholds": {"suspicious_combined": 0.4, "high_combined": 0.4, "high_concordance": 0.4},
        "limitations": [],
    }
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    report = analyze_statistical(parse_beatmap(map_path), model_path)
    assert len(report.segments) == 1
    assert report.combined_score == 0.5
    assert report.suspicious is True
    assert report.high is False
