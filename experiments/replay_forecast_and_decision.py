"""Replay the primary estimates and intervals from the frozen v3 studies.

Extract from the two original synthetic artifacts with `--extract`.
The portable inputs retain identity-level estimands and aggregate calibration
bins. The replay does not recompute card-level forecasts or rerun gameplay.
"""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

RESULTS = Path(__file__).resolve().parents[1] / "results"
RULESET = "bluff-public-pile-v3"
FAMILIES = ("math", "adaptive", "competitive")
SOURCES = (
    ("forecast", "6c466ec3a5423ba8a4fa510349df905ffe2dcd46aa618ee47eee92b8ced77e8a",
     "synthetic_shadow_predictive_stage3x_gate", "delta_brier_adj", "usable"),
    ("decision", "5e9f968f86de7ebe3089d76c9c189968d7f2697359d27d0fd9299b6a66cebd49",
     "synthetic_acting_flagship_joint_channel_stage3y_gate", "point_i", "complete"),
)


def estimate(study):
    groups = [
        [row["effect"] for row in study["identities"]
         if row["family"] == family and row["included"] and row["effect"] is not None]
        for family in FAMILIES
    ]
    if not all(groups):
        raise ValueError("All preregistered families must contribute")
    point = sum(sum(values) / len(values) for values in groups) / len(groups)
    rng = Random(study["bootstrap_seed"])
    draws = sorted(
        sum(sum(rng.choice(values) for _ in values) / len(values) for values in groups)
        / len(groups) for _ in range(study["bootstrap_draws"])
    )
    return point, [draws[int(q * (len(draws) - 1))] for q in (0.025, 0.975)]


def extract(paths):
    artifact = {"ruleset": RULESET, "studies": {}}
    for path, (label, digest, evidence, effect, included) in zip(paths, SOURCES, strict=True):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Source SHA-256 mismatch for {label}")
        data = json.loads(raw)
        if data["ruleset_id"] != RULESET or data["evidence"] != evidence or data["exploratory"]:
            raise ValueError(f"Unexpected study provenance for {label}")
        entries = data["per_identity"]
        if label == "forecast":
            entries = sorted(entries, key=lambda row: row["global_identity_index"])
        evaluation = data["evaluation"]
        config = data["configuration"]
        study = {
            "source_sha256": digest, "evidence": evidence,
            "verdict": evaluation["verdict"],
            "bootstrap_seed": evaluation["bootstrap"]["seed"],
            "bootstrap_draws": evaluation["bootstrap"]["draws"],
            "protocol": {key: config[key] for key in (
                "analysis_seeds", "confirmatory_seed_base", "decision_cap",
                "game_seconds", "plan_sha256", "schedules",
            )},
            "identities": [
                {"index": row["global_identity_index"], "family": row["family"],
                 "included": row[included], "effect": row[effect]}
                for row in entries
            ],
        }
        if label == "forecast":
            study["calibration_bins"] = [
                {key: bin_row[key] for key in ("lo", "hi", "mean_predicted", "observed_frequency", "n")}
                for bin_row in evaluation["deciles_p_adj"]
            ]
        point, interval = estimate(study)
        if point != evaluation["primary_point"] or interval != evaluation["bootstrap"]["ci95"]:
            raise ValueError(f"Primary estimate replay does not match {label} archive")
        artifact["studies"][label] = study
    return artifact


def render(artifact):
    lines = [
        "# Forecast quality and decision quality", "",
        "Two frozen synthetic studies under `bluff-public-pile-v3`. They estimate",
        "different quantities on separate panels. The forecast study asks whether",
        "the learner predicts challenges better. The acting study asks whether an",
        "intervention driven by its forecasts wins more often after an opponent switch.",
        "", "| Endpoint | Identities | Effect (95% CI) | Protocol verdict |",
        "| --- | ---: | ---: | --- |",
    ]
    labels = {
        "forecast": ("Adjusted challenge Brier difference", 1, ""),
        "decision": ("Post-switch win-rate difference", 100, " pp"),
    }
    for key, (label, scale, unit) in labels.items():
        study = artifact["studies"][key]
        point, (lo, hi) = estimate(study)
        usable = sum(row["included"] and row["effect"] is not None for row in study["identities"])
        digits = 2 if unit else 4
        values = f"{point * scale:+.{digits}f}{unit} [{lo * scale:+.{digits}f}, {hi * scale:+.{digits}f}]"
        lines.append(f"| {label} | {usable} | {values} | {study['verdict'].upper()} |")
    lines.extend([
        "", "Negative Brier differences are favorable. Negative win-rate differences",
        "are unfavorable. Intervals use the original family-stratified identity",
        "bootstrap and seeds. The negative acting result is for that particular",
        "intervention. It leaves open the value of other ways to use the forecasts.",
        "Latency is p99-gated, with wall counts descriptive under the Stage 3v protocol.",
        "", "## Challenge calibration", "",
        "![Reliability diagram for adjusted synthetic challenge forecasts](forecast_calibration.png)",
        "", "Adjusted forecast probabilities and observed challenge frequencies on the",
        "protocol's eligible synthetic records. The table reflects that selection",
        "and gives no population-wide challenge rate. Bins with no observations have",
        "no mean. The primary effect separately weights identities.",
        "", "| Probability bin | Observations | Mean forecast | Observed frequency |",
        "| --- | ---: | ---: | ---: |",
    ])
    for row in artifact["studies"]["forecast"]["calibration_bins"]:
        predicted, observed = row["mean_predicted"], row["observed_frequency"]
        values = f"{predicted:.3f} | {observed:.3f}" if row["n"] else "— | —"
        lines.append(f"| {row['lo']:.1f}–{row['hi']:.1f} | {row['n']} | {values} |")
    lines.extend([
        "", "## Reproduce the report", "", "```bash",
        "python -m experiments.replay_forecast_and_decision",
        "```", "",
        "To regenerate the calibration figure, install `matplotlib==3.11.0` and",
        "run the same command with `--plot`.",
        "", "The [portable inputs](forecast_and_decision_inputs.json) include the",
        "identity-level effects, source SHA-256 values, original study seeds and",
        "aggregate calibration bins. This regenerates the primary inference and",
        "table from frozen intermediate results. Full game regeneration and the",
        "complete protocol verdict require the original runners and artifacts.",
        "These simulator outcomes do not establish human strength or live-demo performance.", "",
    ])
    return "\n".join(lines)


def plot_calibration(artifact):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    bins = [row for row in artifact["studies"]["forecast"]["calibration_bins"] if row["n"]]
    figure = Figure(figsize=(6, 5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")
    ax.scatter(
        [row["mean_predicted"] for row in bins],
        [row["observed_frequency"] for row in bins],
        s=[20 + 2 * row["n"] ** 0.5 for row in bins],
        color="#2563eb", edgecolor="#ffffff", linewidth=0.8, label="Reported bins",
    )
    ax.set(
        xlim=(-0.02, 1.02), ylim=(-0.02, 1.04), aspect="equal",
        xlabel="Mean predicted challenge probability",
        ylabel="Observed challenge frequency",
        title="Challenge calibration on eligible synthetic records",
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    figure.savefig(RESULTS / "forecast_calibration.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, nargs=2, metavar=("FORECAST", "ACTING"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    inputs = RESULTS / "forecast_and_decision_inputs.json"
    report = RESULTS / "forecast_and_decision.md"
    if args.extract:
        artifact = extract(args.extract)
        inputs.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        artifact = json.loads(inputs.read_text(encoding="utf-8"))
    if args.plot:
        plot_calibration(artifact)
    output = render(artifact)
    if args.check:
        if report.read_text(encoding="utf-8") != output:
            parser.error("generated report is stale")
    else:
        report.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
