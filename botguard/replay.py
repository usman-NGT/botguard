"""Replay a finished conversation through the detector (used offline and by the Langfuse scorer)."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

from .detector import BotLoopDetector, DetectorConfig, Turn


def summarize(turns: Iterable[Dict], cfg: Optional[DetectorConfig] = None) -> Dict:
    """turns: dicts with role, text, t, optional cost_usd. Stops at the first 'stop'."""
    turns = list(turns)
    det = BotLoopDetector(cfg or DetectorConfig())
    first = {"flag": None, "escalate": None, "wrap_up": None, "stop": None}
    peak_bot, peak_loop, last = 0.0, 0.0, None
    for i, t in enumerate(turns):
        last = det.observe(Turn(t["role"], t.get("text") or "", float(t["t"]), float(t.get("cost_usd") or 0.0)))
        peak_bot, peak_loop = max(peak_bot, last.bot_likelihood), max(peak_loop, last.loop_score)
        if last.action != "continue" and first[last.action] is None:
            first[last.action] = i
        if last.action == "stop":
            break
    stop_at = first["stop"]
    after = turns[stop_at + 1:] if stop_at is not None else []
    worst = ("stop" if stop_at is not None else "wrap_up" if first["wrap_up"] is not None
             else "escalate" if first["escalate"] is not None else "flag" if first["flag"] is not None else "continue")
    return {
        "turns": len(turns),
        "peak_bot_likelihood": round(peak_bot, 3),
        "peak_loop_score": round(peak_loop, 3),
        "first_flag": first["flag"], "first_wrap_up": first["wrap_up"],
        "first_escalate": first["escalate"], "stop_at": stop_at,
        "stop_reason": last.reason if (last and stop_at is not None) else "",
        "worst_action": worst,
        "saved_turns": len(after),
        "saved_cost_usd": round(sum(float(t.get("cost_usd") or 0.0) for t in after), 6),
        "total_cost_usd": round(sum(float(t.get("cost_usd") or 0.0) for t in turns), 6),
        "signals": last.signals if last else {},
    }
