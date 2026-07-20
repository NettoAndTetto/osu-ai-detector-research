from __future__ import annotations

import json
from pathlib import Path

from scripts.train_content_detector import (
    MapSpec,
    _extract_all as extract_all_content,
    _extract_one as extract_one_content,
    _extractor_fingerprint as content_fingerprint,
    _feature_payload_sha256 as content_payload_sha,
)
from scripts.train_forensic_detector import (
    _extract_all as extract_all_forensic,
    _extract_one as extract_one_forensic,
    _extractor_fingerprint as forensic_fingerprint,
    _feature_payload_sha256 as forensic_payload_sha,
)


def _chart(path: Path) -> Path:
    objects = "\n".join(
        f"{64 + (index % 8) * 48},{64 + (index % 5) * 48},{1000 + index * 1000},1,0,0:0:0:0:"
        for index in range(30)
    )
    path.write_text(
        "osu file format v14\n\n"
        "[General]\nMode:0\n\n"
        "[Metadata]\nBeatmapSetID:7\nBeatmapID:-1\n\n"
        "[Difficulty]\nCircleSize:4\nOverallDifficulty:8\nApproachRate:9\nSliderMultiplier:1.4\n\n"
        "[TimingPoints]\n0,500,4,2,1,70,1,0\n\n"
        f"[HitObjects]\n{objects}\n",
        encoding="utf-8",
    )
    return path


def test_content_cache_rebinds_current_provenance_and_seals_features(tmp_path: Path) -> None:
    chart = _chart(tmp_path / "map.osu")
    old = MapSpec(str(chart), 1, "set:7", "old-generator", None, "old-manifest")
    current = MapSpec(str(chart), 1, "set:7", "v30", None, "new-manifest:sha256=abc")
    fingerprint = content_fingerprint(32)
    item = extract_one_content(old, 32, fingerprint)
    assert item["feature_payload_sha256"] == content_payload_sha(item)
    cache = tmp_path / "content.jsonl"
    cache.write_text(json.dumps(item) + "\n", encoding="utf-8")

    loaded = extract_all_content([current], 32, 1, cache)
    assert loaded[0]["spec"]["generator"] == "v30"
    assert loaded[0]["spec"]["provenance"] == current.provenance
    persisted = json.loads(cache.read_text(encoding="utf-8"))
    assert persisted["spec"] == loaded[0]["spec"]
    persisted["windows"][0]["object_count"] += 1
    assert persisted["feature_payload_sha256"] != content_payload_sha(persisted)


def test_content_cache_rebinds_across_machine_paths_by_sealed_bytes(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    old_chart = _chart(tmp_path / "old" / "map.osu")
    new_chart = tmp_path / "new" / "map.osu"
    new_chart.parent.mkdir()
    new_chart.write_bytes(old_chart.read_bytes())
    old = MapSpec(str(old_chart), 1, "set:7", "old", None, "old")
    current = MapSpec(str(new_chart), 1, "set:7", "current", None, "current")
    cache = tmp_path / "portable-content.jsonl"
    cache.write_text(
        json.dumps(extract_one_content(old, 32, content_fingerprint(32))) + "\n",
        encoding="utf-8",
    )
    loaded = extract_all_content([current], 32, 1, cache)
    assert loaded[0]["spec"]["path"] == str(new_chart)
    assert loaded[0]["spec"]["generator"] == "current"


def test_forensic_cache_has_source_code_fingerprint_and_rebinds_metadata(tmp_path: Path) -> None:
    chart = _chart(tmp_path / "map.osu")
    old = MapSpec(str(chart), 1, "set:7", "old-generator", None, "old")
    current = MapSpec(str(chart), 1, "set:7", "v32", None, "new-lineage")
    fingerprint = forensic_fingerprint()
    assert len(fingerprint) == 64
    item = extract_one_forensic(old, fingerprint)
    assert item["feature_payload_sha256"] == forensic_payload_sha(item)
    cache = tmp_path / "forensic.jsonl"
    cache.write_text(json.dumps(item) + "\n", encoding="utf-8")

    loaded = extract_all_forensic([current], 1, cache)
    assert loaded[0]["extractor_fingerprint"] == fingerprint
    assert loaded[0]["spec"]["generator"] == "v32"
    assert loaded[0]["spec"]["provenance"] == "new-lineage"
    persisted = json.loads(cache.read_text(encoding="utf-8"))
    assert persisted["spec"] == loaded[0]["spec"]
