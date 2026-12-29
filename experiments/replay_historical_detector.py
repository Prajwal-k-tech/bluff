"""Regenerate the historical detector report from frozen synthetic outcomes.

The optional extraction step accepts the original hash-verified study JSON,
or the private ZIP containing it. Only synthetic paired outcomes, schedule
identifiers, and study provenance enter the portable artifact.

This replays scoring for an archived experiment. It does not rerun gameplay.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

MEMBER = "data/canonical_component_parameter_holdout_acesfirst_seed2026100605_r8.json"
SOURCE_SHA256 = "13e2fce1e8106b1a5795fbe3957aebda30c45ccdfd20232e367462244cc9099f"
DETECTOR = "hybrid-head-bc42"
CONTROL = "hybrid-head-no-detector"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def extract(source):
    if source.suffix == ".zip":
        with ZipFile(source) as archive:
            raw = archive.read(MEMBER)
    else:
        raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Archived source SHA-256 mismatch")
    study = json.loads(raw)
    protocol = study["protocol"]
    pairs = defaultdict(dict)
    for row in study["rows"]:
        arm = row["candidate"]
        if arm not in (DETECTOR, CONTROL):
            continue
        key = tuple(row[field] for field in (
            "scenario", "mode", "replicate", "identity", "session", "game",
            "seed", "candidate_seat", "active_profile",
        ))
        if arm in pairs[key]:
            raise ValueError("Duplicate outcome for paired schedule")
        pairs[key][arm] = int(row["score"] * 2)
    return {
        "source_sha256": SOURCE_SHA256,
        "ruleset": protocol["ruleset_id"],
        "game_seed": protocol["seed"],
        "bootstrap_seed": protocol["seed"] + 17,
        "original_game_count": len(study["rows"]),
        "pair_columns": ["scenario", "memory", "block", "identity", "session",
                         "game", "seed", "seat", "active_profile", "detector", "control"],
        "score_encoding": {"0": "loss", "1": "draw", "2": "win"},
        "pairs": [[*key, scores[DETECTOR], scores[CONTROL]]
                  for key, scores in sorted(pairs.items())],
    }


def render(artifact):
    groups = defaultdict(list)
    for row in artifact["pairs"]:
        groups[tuple(row[:2])].append(row)
    lines = [
        "# Historical detector ablation", "",
        "Synthetic Aces-first experiment. The current hosted game uses a different ruleset.",
        "The command below regenerates this table from paired outcome rows.", "",
        "```bash", "python -m experiments.replay_historical_detector", "```", "",
        "Score is win + half a draw. Intervals are pointwise 95% bootstrap intervals",
        "over eight replicate blocks, with 2,000 resamples. Positive values favor",
        "the detector. The compared policies share the schedule and candidate seat.", "",
        "| Scenario | Memory | Pairs | Detector W–L–D | Control W–L–D | Difference, pp (95% CI) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    def record(rows, index):
        counts = Counter(row[index] for row in rows)
        return f"{counts[2]}–{counts[0]}–{counts[1]}"

    for (scenario, mode), rows in sorted(groups.items()):
        blocks = defaultdict(list)
        for row in rows:
            blocks[row[2]].append((row[-2] - row[-1]) / 2)
        values = np.array([np.mean(blocks[block]) for block in sorted(blocks)])
        rng = np.random.default_rng(artifact["bootstrap_seed"])
        draws = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
        # Mirror the published removal contrast, then reverse sign for detector advantage.
        removal_lo, removal_hi = np.quantile(-draws, [0.025, 0.975])
        lo, hi = -removal_hi, -removal_lo
        lines.append(
            f"| {scenario} | {mode} | {len(rows)} | {record(rows, -2)} | "
            f"{record(rows, -1)} | {100 * values.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |"
        )
    lines.extend([
        "", "The [paired results](historical_detector_pairs.json) preserve the game",
        "and bootstrap seeds, schedule keys, ruleset, and source checksum. The third",
        "arm of the original trial evaluated removal of the action network and is",
        "outside this detector-only comparison.", "",
        "This is an analysis replay of a historical synthetic experiment. It gives",
        "no estimate of improvement against people or under the live ruleset.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    pairs = RESULTS / "historical_detector_pairs.json"
    report = RESULTS / "historical_detector.md"
    if args.extract:
        artifact = extract(args.extract)
        pairs.write_text(json.dumps(artifact, separators=(",", ":")) + "\n", encoding="utf-8")
    else:
        artifact = json.loads(pairs.read_text(encoding="utf-8"))
    expected = render(artifact)
    if args.check:
        if report.read_text(encoding="utf-8") != expected:
            parser.error("generated results table is stale")
    else:
        report.write_text(expected, encoding="utf-8")


if __name__ == "__main__":
    main()
