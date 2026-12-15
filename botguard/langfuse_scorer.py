"""Part 2 of the Langfuse integration: score past sessions in bulk.

Reads conversations already stored in Langfuse, replays each session through the
detector, and writes session scores back (bot_likelihood, loop_score,
bot_guard_action, wasted_cost_usd). Run it on a schedule (cron, CI) or once over
your history to see how much bot-to-bot traffic you already have.

Two ways to read conversations:
  --source turns        sessions logged by LangfuseBotGuard ("conversation.turn" spans)
  --source generations  ANY Langfuse app, no code change: each LLM generation in a
                        session is read as (last user message -> model reply)

Usage:
  export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_BASE_URL=https://cloud.langfuse.com
  python -m botguard.langfuse_scorer --since-hours 24 --source generations --dry-run
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

from .detector import DetectorConfig
from .langfuse_guard import TURN_NAME, write_session_scores
from .replay import summarize


def _ts(x: Optional[dt.datetime]) -> Optional[float]:
    return x.timestamp() if x else None


def _text(content: Any) -> str:
    """Pull plain text out of the usual message shapes."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "content" in content:
            return _text(content["content"])
        if "text" in content:
            return _text(content["text"])
        return ""
    if isinstance(content, list):
        return " ".join(_text(c) for c in content if not isinstance(c, dict) or c.get("type", "text") == "text")
    return str(content)


def _last_user_message(inp: Any) -> str:
    msgs = inp.get("messages", inp) if isinstance(inp, dict) else inp
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                return _text(m.get("content"))
        return ""
    return _text(msgs)


def _reply_text(out: Any) -> str:
    if isinstance(out, dict) and "choices" in out:  # raw OpenAI response
        try:
            return _text(out["choices"][0]["message"])
        except (KeyError, IndexError, TypeError):
            return ""
    if isinstance(out, list) and out and isinstance(out[-1], dict):
        return _text(out[-1])
    return _text(out)


def turns_from_turn_spans(obs: Iterable[Any]) -> List[Dict]:
    rows = []
    for o in obs:
        inp = o.input if isinstance(o.input, dict) else {}
        md = o.metadata or {}
        role = inp.get("role") or md.get("role")
        if role not in ("agent", "counterpart"):
            continue
        t = md.get("t")
        rows.append({"role": role, "text": _text(inp.get("text")),
                     "t": float(t) if t is not None else _ts(o.start_time),
                     "cost_usd": float(md.get("cost_usd") or 0.0)})
    return sorted(rows, key=lambda r: r["t"])


def turns_from_generations(obs: Iterable[Any]) -> List[Dict]:
    rows = []
    for o in sorted(obs, key=lambda o: o.start_time):
        user, reply = _last_user_message(o.input), _reply_text(o.output)
        start, end = _ts(o.start_time), _ts(o.end_time) or _ts(o.start_time)
        if user and (not rows or rows[-1]["text"] != user):
            rows.append({"role": "counterpart", "text": user, "t": start, "cost_usd": 0.0})
        if reply:
            rows.append({"role": "agent", "text": reply, "t": end, "cost_usd": float(o.total_cost or 0.0)})
    return rows


def fetch(lf: Any, since: dt.datetime, source: str, page_size: int = 1000) -> Dict[str, List[Any]]:
    """All matching observations since `since`, grouped by session id."""
    kwargs: Dict[str, Any] = dict(from_start_time=since, limit=page_size, parse_io_as_json=True)
    if source == "turns":
        kwargs.update(name=TURN_NAME, fields="core,basic,io,metadata")
    else:
        kwargs.update(type="GENERATION", fields="core,basic,io,usage")
    by_session: Dict[str, List[Any]] = defaultdict(list)
    cursor = None
    while True:
        page = lf.api.observations.get_many(cursor=cursor, **kwargs)
        for o in page.data:
            if o.session_id:
                by_session[o.session_id].append(o)
        cursor = page.meta.cursor if page.meta else None
        if not cursor:
            return by_session


def score_sessions(lf: Any, by_session: Dict[str, List[Any]], source: str, cfg: DetectorConfig,
                   dry_run: bool) -> List[Dict]:
    results = []
    for sid, obs in by_session.items():
        turns = turns_from_turn_spans(obs) if source == "turns" else turns_from_generations(obs)
        if len(turns) < 4:
            continue
        s = summarize(turns, cfg)
        s["session_id"] = sid
        results.append(s)
        if not dry_run:
            write_session_scores(lf, sid, s["peak_bot_likelihood"], s["peak_loop_score"], s["worst_action"],
                                 comment=s["stop_reason"] or s["worst_action"], source="batch_scorer")
            lf.create_score(name="wasted_cost_usd", value=s["saved_cost_usd"], session_id=sid,
                            data_type="NUMERIC", score_id=f"{sid}-wasted_cost_usd",
                            comment="cost after the point where the guard would have stopped")
    if not dry_run:
        lf.flush()
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since-hours", type=float, default=24)
    p.add_argument("--source", choices=["turns", "generations"], default="generations")
    p.add_argument("--no-timing", action="store_true", help="ignore reply timing (email, async channels)")
    p.add_argument("--dry-run", action="store_true", help="print results, write nothing")
    a = p.parse_args()

    from langfuse import get_client  # reads LANGFUSE_* environment variables
    lf = get_client()
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=a.since_hours)
    results = score_sessions(lf, fetch(lf, since, a.source), a.source,
                             DetectorConfig(use_timing=not a.no_timing), a.dry_run)
    results.sort(key=lambda r: (r["worst_action"] != "stop", -r["saved_cost_usd"]))
    print(f"{'session':<40} {'turns':>5} {'bot':>5} {'loop':>5} {'action':<9} {'wasted $':>9}")
    for r in results:
        print(f"{r['session_id'][:40]:<40} {r['turns']:>5} {r['peak_bot_likelihood']:>5.2f} "
              f"{r['peak_loop_score']:>5.2f} {r['worst_action']:<9} {r['saved_cost_usd']:>9.4f}")
    flagged = [r for r in results if r["worst_action"] in ("stop", "wrap_up")]
    print(f"\n{len(results)} sessions scored, {len(flagged)} look like bot loops, "
          f"${sum(r['saved_cost_usd'] for r in flagged):.4f} spent after the point the guard would stop."
          + (" (dry run: nothing written)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
