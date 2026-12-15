# botguard: is your AI talking to another bot, and getting nowhere?

A small detector, a simulation harness to test it, and a Langfuse integration.

It watches a conversation message by message and answers two questions:

- **bot_likelihood**: is the other side probably a bot? (0 to 1)
- **loop_score**: has the conversation stopped making progress? (0 to 1)

and returns one action: `continue`, `flag`, `escalate` (stuck, but probably a human, so hand to a person), `wrap_up` (send one closing message that needs no reply), or `stop` (end without replying).

`stop` means **send nothing**. In real bot-to-bot loops, a polite "I won't reply further" is just another message the other bot answers.

## How it decides

It never asks "does this text sound like AI?" Studies show AI-text detectors break under small edits. It uses behaviour instead:

| Signal | What it looks at | Strength |
| --- | --- | --- |
| Self-declaration | "I'm an AI assistant", "on behalf of my user". The EU AI Act (Art. 50, since Aug 2026) makes compliant bots say this | Strong, precise |
| Reply speed | Characters per second of a reply vs. a fast human typist (12/s) | Strong in live chat, off for email |
| Courtesy share | How much of each reply is thanks, you're welcome, anything else | Medium |
| Timing regularity | Bots answer at a steady pace, humans don't | Weak |
| Progress | Does each message add new content words, or repeat recent ones? | Drives `loop_score` |

Hard backstops apply to everyone: `max_turns` and `max_cost_usd`.

## 1. Run the simulation (2 minutes, no API key)

```bash
pip install -r requirements.txt
python sim/simulate.py --mode mock          # 200 bot-bot + 200 human-bot conversations
python sim/evaluate.py                      # report in results/report.md
python sim/evaluate.py --no-timing          # as if it were email
python -m pytest -q tests
```

Mock results (seed 7). **Both sides come from templates, so this only proves the pipeline works.**

| | Result |
| --- | --- |
| Bot pairs identified | 89% |
| Plain polite bot loops stopped | 100%, median at turn 12 |
| "Humanized" bots (fake typing delays, no self-declaration) | 37% stopped, the other 63% escalated: the loop still ends, but the bot isn't recognised |
| Humans wrongly flagged / wrapped up / stopped | 0% / 0% / 0% |
| Without timing (email) | 85% of bots identified, 1% of humans got a wrong wrap-up |

## 2. Get real evidence

```bash
pip install openai
export OPENAI_API_KEY=...                   # any OpenAI-compatible provider: add --base-url
python sim/simulate.py --mode llm --n-bot 100 --n-human 0 --human-file my_real_chats.jsonl
python sim/evaluate.py
```

- **Bot side:** two real LLM agents talk to each other, timed by real API latency.
- **Human side:** use **real** human conversations (export from your support tool or Langfuse) in this format, one per line:
  `{"id": "c1", "turns": [{"role": "counterpart", "text": "hi i need...", "t": 0}, {"role": "agent", "text": "...", "t": 1.4}]}`
  Without a file, an LLM role-plays a human with a typing-speed model. That's labelled `simulated_human` and is weaker evidence.

What to look for: humans wrongly **stopped** must be about 0. Bots caught should be high. Then tune `DetectorConfig`.

## 3. Add it to Langfuse

Langfuse evaluators score conversations *after* they happen, and Langfuse doesn't know when a session has ended. So you can't stop a live loop with Langfuse alone. The integration has two parts.

### Part A: real-time guard (inside your agent)

```python
from botguard.langfuse_guard import LangfuseBotGuard

guard = LangfuseBotGuard(session_id=conversation_id)   # uses LANGFUSE_* env vars

d = guard.on_counterpart(incoming_text)                 # every incoming message
if d.action == "stop":       end_chat()                 # send nothing
elif d.action == "escalate": hand_to_human()
else:
    reply = my_agent(incoming_text) if d.action != "wrap_up" else "This conversation is complete; no reply needed."
    guard.on_agent(reply, cost_usd=llm_call_cost)
    send(reply)
guard.close()                                           # at the end
```

Full runnable demo with two LLMs: `python examples/agent_with_guard.py`.

### Part B: batch scorer (works on any existing Langfuse project, no code change)

```bash
export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_BASE_URL=https://cloud.langfuse.com
python -m botguard.langfuse_scorer --since-hours 168 --source generations --dry-run   # look first
python -m botguard.langfuse_scorer --since-hours 24  --source generations              # write scores
```

- `--source generations` reads every LLM call in each session as "last user message → model reply". It needs your traces to have a session ID.
- `--source turns` reads the `conversation.turn` spans the guard writes.
- Run it hourly from cron or CI. Score IDs are fixed per session, so re-runs update rather than duplicate.

### What you see in Langfuse

| Where | What |
| --- | --- |
| Sessions table | Scores `bot_likelihood`, `loop_score`, `bot_guard_action`, and from the scorer `wasted_cost_usd` (money spent after the point the guard would have stopped) |
| Inside a session | One `conversation.turn` span per message and one `bot_guard` guardrail observation per decision (level WARNING when action isn't `continue`) |
| Dashboards and alerts | Chart the scores, and set a Langfuse monitor to post to Slack or a webhook. Check that your Langfuse version's monitors support score metrics |

Verified against Langfuse Python SDK 5.3.0: the guard sends spans to `/api/public/otel/v1/traces` and session scores to `/api/public/scores`. The scorer reads `/api/public/v2/observations` (the v3 endpoints were removed on Langfuse Cloud in Nov 2026). It was tested with a local stand-in server, not a live Langfuse account.

## Limits (read before trusting it)

- Bots that add fake human delays and don't declare themselves are the hard case. Only progress (loop) detection catches them, and then the result is `escalate`, not `stop`.
- Timing means nothing for email or queued channels: use `use_timing=False`.
- Courtesy and self-declaration patterns are English-first, with a few Roman Urdu and Spanish examples. Add your languages in `botguard/signals.py`.
- Thresholds are first guesses. Tune them on real data before letting `stop` act in production. Start by running in "flag only" mode.

## Next steps

1. Run `--mode llm` with real human logs, then tune thresholds.
2. Run the batch scorer in `--dry-run` over a week of a real Langfuse project and measure `wasted_cost_usd`. That's the number that sells this.
3. Later: package Part B as a Langfuse code evaluator on a self-hosted HTTP executor, and read agent identity signals (Web Bot Auth, Personal Agent Protocol) when they're present.
