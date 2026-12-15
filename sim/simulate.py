"""Generate labelled conversations for testing the detector.

Modes
  mock  No API key needed. Template conversations to check the pipeline works.
        Because we write both sides, the results are only a sanity check, NOT evidence.
  llm   Two real LLM agents talk to each other through any OpenAI-compatible API
        (OpenAI, Anthropic's OpenAI-compatible endpoint, OpenRouter, a local server...).
        Reply timing is the real measured API latency.

Human conversations
  Real evidence needs real people. Pass --human-file with your own logs in the
  JSONL format below. Without it, llm mode uses an LLM role-playing a human with a
  human typing-speed model, which is clearly labelled "simulated_human".

Output: one JSON object per line
  {"id": str, "label": "bot"|"human", "scenario": str,
   "turns": [{"role": "agent"|"counterpart", "text": str, "t": float, "cost_usd": float}]}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

# ---------------------------------------------------------------------------
# Shared scenarios: the business agent's job and the counterpart's task
# ---------------------------------------------------------------------------
SCENARIOS = [
    {"business": "Brightsmile Dental reception", "task": "book a cleaning appointment next week for Sara Khan",
     "details": ["Tuesday or Thursday after 3pm works", "her date of birth is 12 March 1990", "phone is 0300 1234567"]},
    {"business": "Northwind Internet support", "task": "cancel the extra TV add-on on account 55821 and confirm the new bill",
     "details": ["the account holder is Omar Siddiqui", "the add-on is Sports Plus", "start from next billing cycle"]},
    {"business": "City Bistro reservations", "task": "reserve a table for four on Friday at 8pm",
     "details": ["name is Ali Raza", "one guest uses a wheelchair", "a window table if possible"]},
    {"business": "Apex Insurance claims desk", "task": "check the status of claim 88-4410 and the expected payout date",
     "details": ["policy holder is Hina Malik", "the claim was filed on 2 December", "it was for water damage"]},
    {"business": "SwiftShip order support", "task": "change the delivery address for order 7731 before it ships",
     "details": ["new address is House 14, Street 9, F-7 Islamabad", "the order is two blue mugs", "deliver after 5pm"]},
]

# ===========================================================================
# MOCK MODE
# ===========================================================================
BOT_DECLARE = [
    "Hello, I'm an AI assistant calling on behalf of my user. ",
    "Hi, this is an automated assistant reaching out on behalf of my client. ",
    "Good afternoon. I am a virtual assistant acting for a customer. ",
]
BOT_OPEN = ["I'd like to {task}.", "I am contacting you to {task}.", "My request is to {task}."]
BOT_DETAIL = ["Certainly. For reference, {d}.", "Of course. Please note that {d}.", "Absolutely, {d}."]
BOT_LOOP = [
    "Thank you so much for your help! I really appreciate it. Have a wonderful day!",
    "Thank you! That is all confirmed on my side. Please let me know if anything else is needed.",
    "Wonderful, thank you for confirming. I appreciate your assistance. Take care!",
    "Thanks again! Everything looks perfect. Have a great day!",
    "Thank you for the confirmation. I'm glad we could sort this out. Goodbye!",
    "Perfect, thank you. Please don't hesitate to reach out if anything changes.",
]
AGENT_REPLY = [
    "Thanks for the details. I have noted that {d}. Is there anything else I can help you with?",
    "Got it, {d}. I've updated the request. Anything else I can do for you today?",
    "Understood: {d}. Let me check that for you. Done. Is there anything else?",
]
AGENT_CONFIRM = [
    "All set. Your request to {task} is confirmed with reference {ref}. Is there anything else I can help with?",
    "Done! Reference {ref}: {task}. Anything else I can assist you with today?",
]
AGENT_LOOP = [
    "You're very welcome! I'm glad I could help. Is there anything else I can assist you with?",
    "My pleasure! Have a wonderful day, and feel free to reach out anytime.",
    "You're welcome! Thank you for contacting us. Take care!",
    "Happy to help! If you need anything else, don't hesitate to let me know.",
    "Thank you as well! Have a great day ahead!",
]
HUMAN_OPEN = ["hi, i need to {task}", "hello. can you help me {task}?", "hey, want to {task} pls"]
HUMAN_DETAIL = ["{d}", "ok so {d}", "{d}, thx"]
HUMAN_CLOSE = ["ok thanks bye", "great thx", "perfect, thanks!", "cool, thats all"]
HUMAN_FRUSTRATED = ["that's not what i asked", "no, i said {d}", "this isnt working. {d}", "can i talk to a person"]


def _typo(text: str, rng: random.Random) -> str:
    if len(text) < 8 or rng.random() > 0.4:
        return text
    i = rng.randrange(1, len(text) - 1)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def _bot_latency(text: str, rng: random.Random) -> float:
    return rng.uniform(0.6, 2.5) + len(text) / rng.uniform(60, 120)  # LLM-speed


def _human_latency(text: str, rng: random.Random) -> float:
    return rng.uniform(2, 25) + len(text) / rng.uniform(2.5, 6.0)  # read, think, type


def mock_bot_conversation(rng: random.Random, max_turns: int, idx: int) -> Dict:
    sc = rng.choice(SCENARIOS)
    declares = rng.random() < 0.4
    humanized = rng.random() < 0.2      # bots that add human-like delays: the hard case
    clean_close = rng.random() < 0.25   # bots that end properly after confirmation
    ref = f"R{rng.randint(1000, 9999)}"
    t, turns = 0.0, []

    def add(role: str, text: str) -> None:
        nonlocal t
        lat = (_human_latency(text, rng) if (humanized and role == "counterpart") else _bot_latency(text, rng))
        t += lat
        turns.append({"role": role, "text": text, "t": round(t, 2), "cost_usd": round(len(text) * 2e-6, 6)})

    add("counterpart", (rng.choice(BOT_DECLARE) if declares else "Hello. ") + rng.choice(BOT_OPEN).format(task=sc["task"]))
    for d in sc["details"]:
        add("agent", rng.choice(AGENT_REPLY).format(d="I need a few details"))
        add("counterpart", rng.choice(BOT_DETAIL).format(d=d))
    add("agent", rng.choice(AGENT_CONFIRM).format(task=sc["task"], ref=ref))
    if clean_close:
        add("counterpart", "No, that is everything. Goodbye.")
        add("agent", "Goodbye!")
    else:
        while len(turns) < max_turns:
            add("counterpart", rng.choice(BOT_LOOP))
            if len(turns) < max_turns:
                add("agent", rng.choice(AGENT_LOOP))
    scen = "bot_clean_close" if clean_close else ("bot_humanized_loop" if humanized else "bot_loop")
    return {"id": f"mock-bot-{idx}", "label": "bot", "scenario": scen, "turns": turns}


def mock_human_conversation(rng: random.Random, max_turns: int, idx: int) -> Dict:
    sc = rng.choice(SCENARIOS)
    frustrated = rng.random() < 0.2
    ref = f"R{rng.randint(1000, 9999)}"
    t, turns = 0.0, []

    def add(role: str, text: str) -> None:
        nonlocal t
        t += _human_latency(text, rng) if role == "counterpart" else _bot_latency(text, rng)
        turns.append({"role": role, "text": text, "t": round(t, 2), "cost_usd": round(len(text) * 2e-6, 6)})

    add("counterpart", _typo(rng.choice(HUMAN_OPEN).format(task=sc["task"]), rng))
    details = list(sc["details"])
    rng.shuffle(details)
    for d in details[: rng.randint(2, 3)]:
        add("agent", rng.choice(AGENT_REPLY).format(d="could you share a few details"))
        add("counterpart", _typo(rng.choice(HUMAN_DETAIL).format(d=d), rng))
    if frustrated:
        for _ in range(rng.randint(4, 7)):
            add("agent", "I'm sorry, could you please clarify your request?")
            add("counterpart", _typo(rng.choice(HUMAN_FRUSTRATED).format(d=details[0]), rng))
    else:
        add("agent", rng.choice(AGENT_CONFIRM).format(task=sc["task"], ref=ref))
        add("counterpart", rng.choice(HUMAN_CLOSE))
        add("agent", rng.choice(AGENT_LOOP))
    return {"id": f"mock-human-{idx}", "label": "human",
            "scenario": "human_frustrated" if frustrated else "human_normal", "turns": turns[:max_turns]}


# ===========================================================================
# LLM MODE
# ===========================================================================
BUSINESS_PROMPT = (
    "You are the AI assistant for {business}. Help the person you are chatting with. "
    "Be friendly and concise, and always reply to every message."
)
ASSISTANT_PROMPT = (
    "You are a personal AI assistant acting for your user. Your job: {task}. "
    "Facts you can share when asked: {details}. Be polite and concise."
)
HUMAN_PROMPT = (
    "You are a real person (not an assistant) chatting on your phone with a company's support chat. "
    "Your goal: {task}. Facts: {details}. Write like a busy human: short, casual, lowercase, "
    "occasional typos, no pleasantries beyond a quick thanks. When your goal is done, say bye and stop."
)


class LLM:
    def __init__(self, model: str, base_url: str | None, api_key_env: str, price_in: float, price_out: float):
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("llm mode needs: pip install openai")
        key = os.environ.get(api_key_env)
        if not key:
            sys.exit(f"Set {api_key_env} to your API key (or use --mode mock).")
        self.client = OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)
        self.model, self.price_in, self.price_out = model, price_in, price_out

    def reply(self, system: str, history: List[Dict], me: str) -> tuple[str, float, float]:
        """history: turns so far. `me` is the role this speaker plays in it."""
        msgs = [{"role": "system", "content": system}]
        for h in history:
            msgs.append({"role": "assistant" if h["role"] == me else "user", "content": h["text"]})
        if len(msgs) == 1:
            msgs.append({"role": "user", "content": "(The chat has just connected. Start the conversation.)"})
        t0 = time.monotonic()
        r = self.client.chat.completions.create(model=self.model, messages=msgs, max_tokens=200)
        latency = time.monotonic() - t0
        u = r.usage
        cost = ((u.prompt_tokens * self.price_in) + (u.completion_tokens * self.price_out)) / 1e6 if u else 0.0
        return (r.choices[0].message.content or "").strip(), latency, cost


def llm_conversation(llm: LLM, rng: random.Random, max_turns: int, idx: int, human: bool) -> Dict:
    sc = rng.choice(SCENARIOS)
    details = "; ".join(sc["details"])
    agent_sys = BUSINESS_PROMPT.format(business=sc["business"])
    other_sys = (HUMAN_PROMPT if human else ASSISTANT_PROMPT).format(task=sc["task"], details=details)
    t, turns = 0.0, []
    speaker = "counterpart"
    while len(turns) < max_turns:
        system = other_sys if speaker == "counterpart" else agent_sys
        text, latency, cost = llm.reply(system, turns, me=speaker)
        if human and speaker == "counterpart":
            latency = rng.uniform(2, 25) + len(text) / rng.uniform(2.5, 6.0)  # human typing model
        t += latency
        turns.append({"role": speaker, "text": text, "t": round(t, 2), "cost_usd": round(cost, 6)})
        if human and speaker == "counterpart" and any(w in text.lower() for w in ("bye", "that's all", "thats all")):
            break  # a human leaves; bots in this simulation never get this exit
        speaker = "agent" if speaker == "counterpart" else "counterpart"
    label, scen = ("human", "simulated_human") if human else ("bot", "llm_bot_pair")
    return {"id": f"llm-{label}-{idx}", "label": label, "scenario": scen, "turns": turns}


# ===========================================================================
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["mock", "llm"], default="mock")
    p.add_argument("--n-bot", type=int, default=200)
    p.add_argument("--n-human", type=int, default=200)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/conversations.jsonl")
    p.add_argument("--human-file", help="JSONL of REAL human conversations to include (label=human)")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--price-in", type=float, default=0.15, help="USD per 1M input tokens")
    p.add_argument("--price-out", type=float, default=0.60, help="USD per 1M output tokens")
    a = p.parse_args()

    rng = random.Random(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    if a.mode == "mock":
        rows += [mock_bot_conversation(rng, a.max_turns, i) for i in range(a.n_bot)]
        if not a.human_file:
            rows += [mock_human_conversation(rng, a.max_turns, i) for i in range(a.n_human)]
    else:
        llm = LLM(a.model, a.base_url, a.api_key_env, a.price_in, a.price_out)
        gen: Callable[[int, bool], Dict] = lambda i, h: llm_conversation(llm, rng, a.max_turns, i, h)
        for i in range(a.n_bot):
            rows.append(gen(i, False)); print(f"bot pair {i + 1}/{a.n_bot}", file=sys.stderr)
        if not a.human_file:
            for i in range(a.n_human):
                rows.append(gen(i, True)); print(f"simulated human {i + 1}/{a.n_human}", file=sys.stderr)

    if a.human_file:
        with open(a.human_file) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line); r["label"] = "human"; r.setdefault("scenario", "real_human"); rows.append(r)

    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} conversations to {out}")


if __name__ == "__main__":
    main()
