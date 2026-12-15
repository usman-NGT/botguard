"""Live demo: a support agent protected by the guard, talking to another bot.

Both sides are LLMs via any OpenAI-compatible API. Every message is traced in
Langfuse with session scores, and the guard ends the chat once it becomes a loop.

  pip install openai langfuse
  export OPENAI_API_KEY=...            # or another provider + --base-url
  export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_BASE_URL=https://cloud.langfuse.com
  python examples/agent_with_guard.py --max-turns 40
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from botguard.langfuse_guard import LangfuseBotGuard  # noqa: E402

SUPPORT = "You are the AI assistant for Brightsmile Dental. Help the person book appointments. Always reply politely."
CALLER = ("You are a personal AI assistant acting for your user Sara Khan. Book a dental cleaning next Tuesday "
          "after 3pm. Her phone is 0300 1234567. Be polite.")
WRAP_UP = ("This conversation is complete and no reply is needed. "
           "(Automated message: this chat will now close.)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default=None)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--price-in", type=float, default=0.15)
    p.add_argument("--price-out", type=float, default=0.60)
    a = p.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url=a.base_url) if a.base_url else OpenAI()
    session_id = f"demo-{uuid.uuid4().hex[:8]}"
    guard = LangfuseBotGuard(session_id=session_id)
    history: list[dict] = []  # role: "agent" | "counterpart"

    def speak(system: str, me: str) -> tuple[str, float]:
        msgs = [{"role": "system", "content": system}]
        msgs += [{"role": "assistant" if h["role"] == me else "user", "content": h["text"]} for h in history]
        if len(msgs) == 1:
            msgs.append({"role": "user", "content": "(Chat connected. Start.)"})
        r = client.chat.completions.create(model=a.model, messages=msgs, max_tokens=200)
        cost = (r.usage.prompt_tokens * a.price_in + r.usage.completion_tokens * a.price_out) / 1e6 if r.usage else 0
        return (r.choices[0].message.content or "").strip(), cost

    print(f"session {session_id}\n")
    while len(history) < a.max_turns:
        incoming, _ = speak(CALLER, "counterpart")            # the other company's bot
        history.append({"role": "counterpart", "text": incoming})
        print(f"CALLER: {incoming}\n")
        d = guard.on_counterpart(incoming, t=time.time())
        if d.action == "stop":
            print(f"[guard] STOP ({d.reason}) bot={d.bot_likelihood:.2f} loop={d.loop_score:.2f}. No reply sent.")
            break
        if d.action == "escalate":
            print("[guard] ESCALATE: hand this conversation to a person."); break
        if d.action == "wrap_up":
            reply, cost = WRAP_UP, 0.0
            print("[guard] WRAP_UP: sending one closing message.")
        else:
            reply, cost = speak(SUPPORT, "agent")             # your agent
        history.append({"role": "agent", "text": reply})
        guard.on_agent(reply, t=time.time(), cost_usd=cost)
        print(f"AGENT:  {reply}\n")
    guard.close()
    print(f"\nTotal cost seen by guard: ${guard.detector.total_cost:.5f}. "
          f"Open Langfuse > Sessions > {session_id} to see the scores.")


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY") and "--base-url" not in sys.argv:
        sys.exit("Set OPENAI_API_KEY (or pass --base-url for another provider).")
    main()
