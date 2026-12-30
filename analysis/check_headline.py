"""Fail CI if the landing page table diverges from the generated study report."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
report = (root/"results/forecast_and_decision.md").read_text()
table = report[report.index("| Endpoint"):].split("\n\n",1)[0]
if len(table.splitlines()) != 4 or table not in (root/"README.md").read_text():
    raise SystemExit("README headline differs from generated study report")
