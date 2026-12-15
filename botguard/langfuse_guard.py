"""Part 1 of the Langfuse integration: the real-time guard.

Langfuse evaluators run after the fact, so they can't stop a live loop. This guard
runs inside your agent, decides on every message, and records what it saw in
Langfuse so the session shows up with scores you can filter, chart and alert on.

    from botguard.langfuse_guard import LangfuseBotGuard

    guard = LangfuseBotGuard(session_id=conversation_id)
    decision = guard.on_counterpart(incoming_text)      # every incoming message
    if decision.action == "stop":
        end_conversation()                              # send NOTHING back
    elif decision.action == "escalate":
        hand_to_human()
    else:
        reply = my_agent(incoming_text, wrap_up=(decision.action == "wrap_up"))
        guard.on_agent(reply, cost_usd=cost_of_that_llm_call)
        send(reply)
    ...
    guard.close()                                       # when the conversation ends

What lands in Langfuse (all tied to the session):
  - one span per message, named "conversation.turn" (role + text), which the
    batch scorer can re-read later
  - one guardrail observation per decision, named "bot_guard"
  - session scores: bot_likelihood, loop_score (numeric), bot_guard_action (categorical)
"""

from __future__ import annotations

import time
from typing import Any, Optional

from langfuse import get_client, propagate_attributes

from .detector import BotLoopDetector, Decision, DetectorConfig, Turn

TURN_NAME = "conversation.turn"
GUARD_NAME = "bot_guard"
_SEVERITY = {"continue": 0, "flag": 1, "escalate": 2, "wrap_up": 3, "stop": 4}


def write_session_scores(lf: Any, session_id: str, bot: float, loop: float, action: str,
                         comment: str = "", source: str = "guard") -> None:
    """Session-level scores with fixed IDs, so a later write replaces the earlier one."""
    meta = {"source": source}
    lf.create_score(name="bot_likelihood", value=round(bot, 3), session_id=session_id, data_type="NUMERIC",
                    score_id=f"{session_id}-bot_likelihood", comment=comment, metadata=meta)
    lf.create_score(name="loop_score", value=round(loop, 3), session_id=session_id, data_type="NUMERIC",
                    score_id=f"{session_id}-loop_score", comment=comment, metadata=meta)
    lf.create_score(name="bot_guard_action", value=action, session_id=session_id, data_type="CATEGORICAL",
                    score_id=f"{session_id}-bot_guard_action", comment=comment, metadata=meta)


class LangfuseBotGuard:
    def __init__(self, session_id: str, config: Optional[DetectorConfig] = None,
                 client: Any = None, log_turns: bool = True):
        self.session_id = session_id
        self.lf = client or get_client()
        self.detector = BotLoopDetector(config)
        self.log_turns = log_turns
        self._worst = "continue"
        self._peak_bot = 0.0
        self._peak_loop = 0.0

    def on_counterpart(self, text: str, t: Optional[float] = None) -> Decision:
        """Call when a message arrives from the other side, before your agent answers."""
        return self._observe("counterpart", text, t, 0.0)

    def on_agent(self, text: str, t: Optional[float] = None, cost_usd: float = 0.0) -> Decision:
        """Call right after your agent produced a reply (pass that LLM call's cost)."""
        return self._observe("agent", text, t, cost_usd)

    def close(self) -> None:
        """Write final session scores and flush. Call when the conversation ends."""
        last = self.detector.last
        if last is not None:
            write_session_scores(self.lf, self.session_id, self._peak_bot, self._peak_loop,
                                 self._worst, comment=last.reason)
        self.lf.flush()

    # ------------------------------------------------------------------
    def _observe(self, role: str, text: str, t: Optional[float], cost_usd: float) -> Decision:
        t = time.time() if t is None else t
        decision = self.detector.observe(Turn(role, text, t, cost_usd))  # type: ignore[arg-type]
        self._peak_bot = max(self._peak_bot, decision.bot_likelihood)
        self._peak_loop = max(self._peak_loop, decision.loop_score)

        with propagate_attributes(session_id=self.session_id):
            if self.log_turns:
                with self.lf.start_as_current_observation(
                    name=TURN_NAME, as_type="span",
                    input={"role": role, "text": text},
                    metadata={"role": role, "t": round(t, 3), "cost_usd": cost_usd},
                ):
                    pass
            with self.lf.start_as_current_observation(
                name=GUARD_NAME, as_type="guardrail",
                input={"role": role, "turn_index": decision.turn_index},
                output=decision.as_dict(),
                level="WARNING" if decision.action != "continue" else "DEFAULT",
            ):
                pass

        # Write session scores whenever things get worse, so alerts fire mid-conversation.
        if _SEVERITY[decision.action] > _SEVERITY[self._worst]:
            self._worst = decision.action
            write_session_scores(self.lf, self.session_id, self._peak_bot, self._peak_loop,
                                 decision.action, comment=decision.reason)
        return decision
