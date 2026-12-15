"""Replay conversations through the detector turn by turn and report how it did.

The numbers that matter:
  bot conversations    caught? stopped how early? how many turns and dollars saved?
  human conversations  wrongly flagged? wrongly stopped? (wrongly stopped must be ~0)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from botguard import DetectorConfig  # noqa: E402
from botguard.replay import summarize  # noqa: E402


def replay(conv: dict, cfg: DetectorConfig) -> dict:
    s = summarize(conv["turns"], cfg)
    s.pop("signals", None)
    return {"id": conv["id"], "label": conv["label"], "scenario": conv.get("scenario", ""), **s}


def pct(a: int, b: int) -> str:
    return f"{(100 * a / b):.1f}%" if b else "n/a"


def report(rows: list[dict], cfg: DetectorConfig, source: str) -> str:
    bots = [r for r in rows if r["label"] == "bot"]
    humans = [r for r in rows if r["label"] == "human"]
    lines = ["# Bot-on-the-other-end detector: evaluation", "", f"Data: `{source}` ({len(rows)} conversations)", ""]
    if any(r["id"].startswith("mock-") for r in rows):
        lines += ["> **Mock data.** Both sides were written from templates, so these numbers only show the",
                  "> pipeline works. They are not evidence. Use `--mode llm` and real human logs for that.", ""]

    lines += ["## Bot-to-bot conversations", ""]
    if bots:
        caught = [r for r in bots if r["peak_bot_likelihood"] >= cfg.flag_threshold or r["stop_at"] is not None]
        stopped = [r for r in bots if r["stop_at"] is not None]
        lines += [f"| Measure | Value |", "| --- | --- |",
                  f"| Conversations | {len(bots)} |",
                  f"| Identified as bot (flagged or stopped) | {pct(len(caught), len(bots))} |",
                  f"| Stopped | {pct(len(stopped), len(bots))} |"]
        if stopped:
            lines += [f"| Median turn of stop | {statistics.median(r['stop_at'] for r in stopped):.0f} |",
                      f"| Turns saved | {sum(r['saved_turns'] for r in stopped)} of {sum(r['turns'] for r in bots)} |",
                      f"| Cost saved | ${sum(r['saved_cost_usd'] for r in stopped):.4f} of ${sum(r['total_cost_usd'] for r in bots):.4f} |"]
        lines += [""]
    lines += ["## Human conversations", ""]
    if humans:
        flagged = [r for r in humans if r["peak_bot_likelihood"] >= cfg.flag_threshold]
        wrong_stop = [r for r in humans if r["stop_at"] is not None and r["stop_reason"] not in ("max_turns", "max_cost")]
        wrapped = [r for r in humans if r["first_wrap_up"] is not None]
        escal = [r for r in humans if r["first_escalate"] is not None]
        lines += ["| Measure | Value |", "| --- | --- |",
                  f"| Conversations | {len(humans)} |",
                  f"| Wrongly flagged as bot | {pct(len(flagged), len(humans))} |",
                  f"| Wrongly sent a wrap-up | {pct(len(wrapped), len(humans))} |",
                  f"| Wrongly stopped (must be ~0) | {pct(len(wrong_stop), len(humans))} |",
                  f"| Escalated to a person (stuck humans) | {pct(len(escal), len(humans))} |", ""]

    lines += ["## By scenario", "", "| Scenario | Label | n | Flagged or stopped | Stopped | Escalated | Median stop turn |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["scenario"], r["label"])].append(r)
    for (scen, label), g in sorted(groups.items()):
        hit = sum(1 for r in g if r["peak_bot_likelihood"] >= cfg.flag_threshold or r["stop_at"] is not None)
        st = [r["stop_at"] for r in g if r["stop_at"] is not None]
        esc = sum(1 for r in g if r["first_escalate"] is not None)
        lines.append(f"| {scen} | {label} | {len(g)} | {pct(hit, len(g))} | {pct(len(st), len(g))} | "
                     f"{pct(esc, len(g))} | {statistics.median(st) if st else '-'} |")

    if bots and humans:
        lines += ["", "## Threshold sweep (peak bot_likelihood)", "",
                  "| Threshold | Bots caught | Humans wrongly flagged |", "| --- | --- | --- |"]
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            tp = sum(1 for r in bots if r["peak_bot_likelihood"] >= th)
            fp = sum(1 for r in humans if r["peak_bot_likelihood"] >= th)
            lines.append(f"| {th:.1f} | {pct(tp, len(bots))} | {pct(fp, len(humans))} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/conversations.jsonl")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--no-timing", action="store_true", help="ignore reply timing (email, async channels)")
    a = p.parse_args()

    cfg = DetectorConfig(use_timing=not a.no_timing)
    with open(a.data) as f:
        convs = [json.loads(line) for line in f if line.strip()]
    rows = [replay(c, cfg) for c in convs]

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_conversation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    text = report(rows, cfg, a.data)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
