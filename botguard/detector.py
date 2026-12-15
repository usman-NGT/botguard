"""Streaming detector: feed every message (both sides) in order, get a decision back.

Two scores:
  bot_likelihood  how likely the *other side* is a bot (0..1)
  loop_score      how stuck the conversation is (0..1, 1 = stalled long enough to stop)

Actions, from mildest to strongest:
  continue   nothing to do
  flag       counterpart is probably a bot; tag the session, keep going
  escalate   conversation is stuck but the other side looks human: hand to a person
  wrap_up    probable bot + stalling: send ONE closing message that needs no reply
  stop       probable bot + stalled, or a hard limit hit: end without replying

Why "stop" means *no reply*: in real bot-to-bot loops, a polite "I won't reply
further" is itself a message the other bot answers, which keeps the loop going.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from . import signals as S

Role = Literal["agent", "counterpart"]
Action = Literal["continue", "flag", "escalate", "wrap_up", "stop"]


@dataclass
class Turn:
    role: Role          # "agent" = your AI, "counterpart" = whoever it is talking to
    text: str
    t: float            # seconds (any clock, only differences matter)
    cost_usd: float = 0.0


@dataclass
class DetectorConfig:
    human_max_cps: float = 12.0        # chars/sec faster than a fast human typist (chat)
    min_counterpart_turns: int = 2     # don't judge before this many replies
    history_window: int = 6            # messages looked back for novelty
    novelty_floor: float = 0.30        # below this a turn adds "nothing new"
    dup_ceiling: float = 0.60          # above this a turn is a near-duplicate
    stall_turns_to_stop: int = 6       # consecutive stalled messages (both sides) = full loop
    wrap_up_at: float = 0.5            # loop_score that triggers the closing message
    bot_threshold: float = 0.5         # bot_likelihood needed for wrap_up / stop
    flag_threshold: float = 0.7        # bot_likelihood that tags the session
    max_turns: int = 60                # hard backstop, whoever is on the other side
    max_cost_usd: Optional[float] = None  # hard backstop on money
    use_timing: bool = True            # turn off for email/async channels
    w_speed: float = 0.60
    w_courtesy: float = 0.25
    w_regularity: float = 0.15


@dataclass
class Decision:
    action: Action
    reason: str
    bot_likelihood: float
    loop_score: float
    turn_index: int
    signals: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "action": self.action, "reason": self.reason,
            "bot_likelihood": round(self.bot_likelihood, 3),
            "loop_score": round(self.loop_score, 3), "turn_index": self.turn_index,
            "signals": {k: round(v, 3) for k, v in self.signals.items()},
        }


class BotLoopDetector:
    def __init__(self, config: Optional[DetectorConfig] = None):
        self.cfg = config or DetectorConfig()
        self.turns: List[Turn] = []
        self._cps: List[Optional[float]] = []
        self._latencies: List[float] = []
        self._courtesy: List[float] = []
        self._declared = 0.0
        self._stall_run = 0
        self._cost = 0.0
        self.wrap_up_sent = False
        self.last: Optional[Decision] = None

    # -- public --------------------------------------------------------------
    def observe(self, turn: Turn) -> Decision:
        history = [x.text for x in self.turns[-self.cfg.history_window:]]
        prev = self.turns[-1] if self.turns else None
        self.turns.append(turn)
        self._cost += turn.cost_usd or 0.0

        if turn.role == "counterpart":
            self._declared = max(self._declared, S.self_declared(turn.text))
            self._courtesy.append(S.courtesy_ratio(turn.text))
            if prev is not None and prev.role == "agent":
                lat = turn.t - prev.t
                self._latencies.append(lat)
                self._cps.append(S.chars_per_second(turn.text, lat))

        if len(self.turns) > 2:
            if S.stalled(turn.text, history, self.cfg.novelty_floor, self.cfg.dup_ceiling):
                self._stall_run += 1
            else:
                self._stall_run = 0

        if turn.role == "agent" and self.last and self.last.action == "wrap_up":
            self.wrap_up_sent = True

        self.last = self._decide()
        return self.last

    @property
    def total_cost(self) -> float:
        return self._cost

    # -- scoring -------------------------------------------------------------
    def bot_likelihood(self) -> tuple[float, Dict[str, float]]:
        c = self.cfg
        n = len(self._courtesy)
        speed = S.speed_score(self._cps, c.human_max_cps) if c.use_timing else 0.0
        regular = S.regularity_score(self._latencies) if c.use_timing else 0.0
        courtesy = sum(self._courtesy) / n if n else 0.0
        sig = {"self_declared": self._declared, "speed": speed,
               "regularity": regular, "courtesy": courtesy}
        if self._declared:
            return 0.95, sig
        if n < c.min_counterpart_turns:
            return 0.0, sig
        if c.use_timing:
            score = c.w_speed * speed + c.w_courtesy * courtesy + c.w_regularity * regular
        else:  # without timing only courtesy is left; cap so it can't stop on its own
            score = min(0.6, courtesy)
        return min(1.0, score), sig

    def loop_score(self) -> float:
        return min(1.0, self._stall_run / self.cfg.stall_turns_to_stop)

    def _decide(self) -> Decision:
        c = self.cfg
        idx = len(self.turns) - 1
        bot, sig = self.bot_likelihood()
        loop = self.loop_score()
        sig = {**sig, "stall_run": float(self._stall_run), "cost_usd": self._cost}

        def d(action: Action, reason: str) -> Decision:
            return Decision(action, reason, bot, loop, idx, sig)

        if len(self.turns) >= c.max_turns:
            return d("stop", "max_turns")
        if c.max_cost_usd is not None and self._cost >= c.max_cost_usd:
            return d("stop", "max_cost")
        if loop >= 1.0 and bot >= c.bot_threshold:
            return d("stop", "bot_loop")
        if self.wrap_up_sent and self.turns[-1].role == "counterpart" and bot >= c.bot_threshold:
            return d("stop", "reply_after_wrap_up")
        if loop >= c.wrap_up_at and bot >= c.bot_threshold and not self.wrap_up_sent:
            return d("wrap_up", "bot_stalling")
        if loop >= 1.0:
            return d("escalate", "stuck_with_probable_human")
        if bot >= c.flag_threshold:
            return d("flag", "probable_bot")
        return d("continue", "ok")
