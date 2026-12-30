# Research trail

**How fast should a bot forget?** [Try the change detector](../analysis/bluff_stream_probe.py) · [Inspect the paired intervals](m1_stream_probe.json). The detector adapted faster after a sudden switch but lost accuracy on stable synthetic streams. It failed the advance criterion.

[Follow-up experiment](m2_hazard_probe.md) · Averaging over possible change rates improved predictions over fixed decay across steady, abrupt and gradual synthetic schedules.

[Gameplay transfer test](m3_arena_probe.md) · Forecast gains after switches did not clear every control. The acting policy stayed fixed.

[Matched memory forks](m4_report.md) · Replay the same history against four opponent styles and inspect where adaptation hurts.

[Shared memory experiment](m5_report.md) · See how a response in one context updates forecasts in another.

[Learning from a bluff you never challenge](opening_overlap.md) · A label-free opening model and its paired gameplay test. [Matched-memory follow-up](mixed_memory.md).

[Historical detector ablation](historical_detector.md) uses the earlier rules. Keep its numbers separate from the current experiments.
