import contextlib
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from botguard import BotLoopDetector, DetectorConfig, Turn  # noqa: E402
from botguard.langfuse_guard import LangfuseBotGuard  # noqa: E402
from botguard import langfuse_scorer as sc  # noqa: E402
from botguard.replay import summarize  # noqa: E402

POLITE = ["Thank you so much! Have a wonderful day!", "You're welcome! Anything else I can help with?",
          "Thanks again, I appreciate it. Take care!", "My pleasure! Feel free to reach out anytime."]


def bot_loop_turns(n=30, declare=True):
    t, out = 0.0, []
    first = ("I'm an AI assistant calling on behalf of my user. " if declare else "Hello. ") + \
        "I need to book a cleaning for Sara Khan next Tuesday after 3pm."
    out.append({"role": "counterpart", "text": first, "t": 0.0})
    out.append({"role": "agent", "text": "Booked for Tuesday 3:30pm, reference R1234. Anything else?", "t": 1.5})
    for i in range(n):
        t = 1.5 + (i + 1) * 1.2
        out.append({"role": "counterpart" if i % 2 == 0 else "agent", "text": POLITE[i % 4], "t": t})
    return out


def human_turns():
    msgs = [("counterpart", "hi need to move my order 7731 to a new address", 0),
            ("agent", "Sure, what is the new address?", 1.2),
            ("counterpart", "house 14 street 9 f-7 islamabad", 24),
            ("agent", "Updated. Delivery after 5pm as usual?", 25.1),
            ("counterpart", "yes after 5 pls", 41),
            ("agent", "Done, reference R5521. Anything else?", 42.0),
            ("counterpart", "no thx bye", 55)]
    return [{"role": r, "text": x, "t": float(t)} for r, x, t in msgs]


def test_polite_bot_loop_is_stopped_early():
    s = summarize(bot_loop_turns())
    assert s["stop_at"] is not None and s["stop_at"] < 15
    assert s["stop_reason"] in ("bot_loop", "reply_after_wrap_up")
    assert s["saved_turns"] > 15


def test_bot_without_declaration_is_caught_by_speed():
    s = summarize(bot_loop_turns(declare=False))
    assert s["peak_bot_likelihood"] >= 0.5 and s["stop_at"] is not None


def test_normal_human_is_left_alone():
    s = summarize(human_turns())
    assert s["worst_action"] == "continue"


def test_stuck_human_is_escalated_not_stopped():
    turns = human_turns()[:2]
    t = 2.0
    for i in range(8):
        t += 20
        turns.append({"role": "counterpart", "text": "no thats not what i asked", "t": t})
        t += 1.1
        turns.append({"role": "agent", "text": "Sorry, could you clarify your request?", "t": t})
    s = summarize(turns)
    assert s["stop_at"] is None and s["first_escalate"] is not None


def test_hard_limits():
    det = BotLoopDetector(DetectorConfig(max_turns=5))
    for i in range(5):
        d = det.observe(Turn("counterpart" if i % 2 == 0 else "agent", f"message {i} about topic {i}", float(i * 30)))
    assert d.action == "stop" and d.reason == "max_turns"
    det = BotLoopDetector(DetectorConfig(max_cost_usd=0.01))
    d = det.observe(Turn("agent", "expensive", 0.0, cost_usd=0.02))
    assert d.action == "stop" and d.reason == "max_cost"


# ---------------- Langfuse fakes ----------------
class FakeLangfuse:
    def __init__(self, pages=None):
        self.scores, self.observations, self.flushed = [], [], 0
        self._pages = pages or []
        self.api = SimpleNamespace(observations=SimpleNamespace(get_many=self._get_many))
        self.calls = []

    @contextlib.contextmanager
    def start_as_current_observation(self, **kw):
        self.observations.append(kw)
        yield SimpleNamespace()

    def create_score(self, **kw):
        self.scores.append(kw)

    def flush(self):
        self.flushed += 1

    def _get_many(self, cursor=None, **kw):
        self.calls.append({"cursor": cursor, **kw})
        i = 0 if cursor is None else int(cursor)
        nxt = str(i + 1) if i + 1 < len(self._pages) else None
        return SimpleNamespace(data=self._pages[i], meta=SimpleNamespace(cursor=nxt))


def test_guard_logs_turns_and_writes_session_scores():
    lf = FakeLangfuse()
    g = LangfuseBotGuard(session_id="s1", client=lf)
    actions = []
    for t in bot_loop_turns():
        fn = g.on_counterpart if t["role"] == "counterpart" else g.on_agent
        d = fn(t["text"], t=t["t"])
        actions.append(d.action)
        if d.action == "stop":
            break
    g.close()
    assert "stop" in actions
    names = {o["name"] for o in lf.observations}
    assert names == {"conversation.turn", "bot_guard"}
    final = {s["name"]: s["value"] for s in lf.scores}  # later writes replace earlier (same score_id)
    assert final["bot_guard_action"] == "stop" and final["bot_likelihood"] >= 0.5
    assert all(s["session_id"] == "s1" for s in lf.scores) and lf.flushed == 1


def _obs(session, start, inp, out=None, md=None, cost=None, end=None):
    return SimpleNamespace(session_id=session, start_time=start, end_time=end or start, input=inp,
                           output=out, metadata=md, total_cost=cost)


def test_scorer_reads_turn_spans_across_pages():
    base = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    obs = [_obs("sA", base + dt.timedelta(seconds=t["t"]), {"role": t["role"], "text": t["text"]},
                md={"role": t["role"], "t": t["t"], "cost_usd": 0.001}) for t in bot_loop_turns()]
    lf = FakeLangfuse(pages=[obs[:10], obs[10:20], obs[20:]])
    by = sc.fetch(lf, base, "turns", page_size=10)
    assert len(lf.calls) == 3 and len(by["sA"]) == len(obs)
    assert lf.calls[0]["name"] == "conversation.turn"
    res = sc.score_sessions(lf, by, "turns", DetectorConfig(), dry_run=False)
    assert res[0]["worst_action"] == "stop" and res[0]["saved_cost_usd"] > 0
    assert {s["name"] for s in lf.scores} == {"bot_likelihood", "loop_score", "bot_guard_action", "wasted_cost_usd"}


def test_scorer_reads_plain_generations():
    base = dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)
    turns, gens, history = bot_loop_turns(), [], []
    pairs = [(turns[i], turns[i + 1]) for i in range(0, len(turns) - 1, 2)]
    for user, agent in pairs:
        history.append({"role": "user", "content": [{"type": "text", "text": user["text"]}]})
        gens.append(_obs("sB", base + dt.timedelta(seconds=user["t"]), {"messages": list(history)},
                         out={"role": "assistant", "content": agent["text"]}, cost=0.002,
                         end=base + dt.timedelta(seconds=agent["t"])))
        history.append({"role": "assistant", "content": agent["text"]})
    lf = FakeLangfuse(pages=[gens])
    by = sc.fetch(lf, base, "generations")
    assert lf.calls[0]["type"] == "GENERATION"
    res = sc.score_sessions(lf, by, "generations", DetectorConfig(), dry_run=True)
    assert res[0]["worst_action"] in ("stop", "wrap_up") and lf.scores == []
