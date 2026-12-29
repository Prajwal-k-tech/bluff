# Forecast quality and decision quality

Two frozen synthetic studies under `bluff-public-pile-v3`. They estimate
different quantities on separate panels. The forecast study asks whether
the learner predicts challenges better. The acting study asks whether an
intervention driven by its forecasts wins more often after an opponent switch.

| Endpoint | Identities | Effect (95% CI) | Protocol verdict |
| --- | ---: | ---: | --- |
| Adjusted challenge Brier difference | 81 | -0.1048 [-0.1117, -0.0978] | PASS |
| Post-switch win-rate difference | 81 | -4.63 pp [-7.72, -1.39] | FAIL |

Negative Brier differences are favorable. Negative win-rate differences
are unfavorable. Intervals use the original family-stratified identity
bootstrap and seeds. The negative acting result is for that particular
intervention. It leaves open the value of other ways to use the forecasts.
Latency is p99-gated, with wall counts descriptive under the Stage 3v protocol.

## Challenge calibration

![Reliability diagram for adjusted synthetic challenge forecasts](forecast_calibration.png)

Adjusted forecast probabilities and observed challenge frequencies on the
protocol's eligible synthetic records. The table reflects that selection
and gives no population-wide challenge rate. Bins with no observations have
no mean. The primary effect separately weights identities.

| Probability bin | Observations | Mean forecast | Observed frequency |
| --- | ---: | ---: | ---: |
| 0.0–0.1 | 0 | — | — |
| 0.1–0.2 | 0 | — | — |
| 0.2–0.3 | 23 | 0.268 | 1.000 |
| 0.3–0.4 | 96 | 0.357 | 0.958 |
| 0.4–0.5 | 159 | 0.451 | 0.906 |
| 0.5–0.6 | 898 | 0.572 | 0.971 |
| 0.6–0.7 | 3266 | 0.643 | 0.994 |
| 0.7–0.8 | 3831 | 0.747 | 0.997 |
| 0.8–0.9 | 1591 | 0.841 | 1.000 |
| 0.9–1.0 | 5 | 0.905 | 1.000 |

## Reproduce the report

```bash
python -m experiments.replay_forecast_and_decision
```

To regenerate the calibration figure, install `matplotlib==3.11.0` and
run the same command with `--plot`.

The [portable inputs](forecast_and_decision_inputs.json) include the
identity-level effects, source SHA-256 values, original study seeds and
aggregate calibration bins. This regenerates the primary inference and
table from frozen intermediate results. Full game regeneration and the
complete protocol verdict require the original runners and artifacts.
These simulator outcomes do not establish human strength or live-demo performance.
