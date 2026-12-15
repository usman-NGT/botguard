# botguard

**Detect when your AI agent is talking to another bot, and getting nowhere.**

More AI agents now talk to *other companies'* AI agents: a customer's assistant calls a business's support bot, or a booking agent chats with a reservation bot. When both sides are polite bots, they can loop for hours:

> "Thank you so much, have a wonderful day!" / "You're welcome! Is there anything else I can help with?" / "Thanks again!" / ...

Every call succeeds and each turn is cheap, so dashboards stay green while the bill grows. Spending caps stop it eventually, but only after the money is gone.

botguard watches a conversation message by message, notices **(1)** the other side is probably a bot and **(2)** nothing new is being said, and ends the loop early. It works with [Langfuse](https://langfuse.com) out of the box.

> **Status: early prototype.** Tested on template data only. That proves the pipeline works, not that it's accurate. Evaluation on real LLM-to-LLM conversations and real human chats is in progress. Please don't let it stop production conversations until you've tuned it on your own data.

## What it returns

For each message, two scores and one action:

- `bot_likelihood` (0 to 1): is the other side probably a bot?
- `loop_score` (0 to 1): has the conversation stopped making progress?

| Action | Meaning |
| --- | --- |
| `continue` | Nothing to do |
| `flag` | Probably a bot: tag the session, keep going |
| `escalate` | Stuck, but the other side looks human: hand to a person |
| `wrap_up` | Probable bot, stalling: send one closing message that needs no reply |
| `stop` | Probable bot, stalled (or a hard limit hit): end **without replying** |

`stop` means *send nothing*. In real bot-to-bot loops, a polite "I won't reply further" is just another message the other bot answers.

## How it decides

It never asks "does this text sound like AI?" AI-text detectors are unreliable and break under small edits. It uses behaviour instead:

| Signal | What it looks at |
| --- | --- |
| Self-declaration | "I'm an AI assistant", "calling on behalf of my user". Common because the EU AI Act (Art. 50) requires chatbots to disclose they're AI |
| Reply speed | Characters per second vs. a fast human typist (live chat only) |
| Courtesy share | How much of each reply is thanks, you're welcome, anything else |
| Timing regularity | Bots answer at a steady pace, humans don't |
| Progress | Does each message add new content, or repeat recent ones? Drives `loop_score` |

Hard backstops apply to everyone: `max_turns` and `max_cost_usd`.

## Install

```bash
git clone https://github.com/usman-NGT/botguard && cd botguard
pip install -e ".[langfuse]"        # core has no dependencies; [langfuse] adds the integration
```

## Use it in your agent

```python
from botguard import BotLoopDetector, Turn
import time

det = BotLoopDetector()
d = det.observe(Turn("counterpart", incoming_text, time.time()))
if d.action == "stop":
    end_chat()                       # send nothing
elif d.action == "escalate":
    hand_to_human()
else:
    reply = my_agent(incoming_text)
    det.observe(Turn("agent", reply, time.time(), cost_usd=llm_cost))
    send(reply)
```

## Use it with Langfuse

Langfuse evaluators score conversations after they happen, so on their own they can't stop a live loop. botguard adds two pieces.

**1. Real-time guard.** Same as above, and it also records everything in Langfuse:

```python
from botguard.langfuse_guard import LangfuseBotGuard   # uses LANGFUSE_* environment variables

guard = LangfuseBotGuard(session_id=conversation_id)
d = guard.on_counterpart(incoming_text)
...
guard.on_agent(reply, cost_usd=llm_cost)
guard.close()
```

Each session gets the scores `bot_likelihood`, `loop_score` and `bot_guard_action`. Each message becomes a `conversation.turn` span, and each decision a `bot_guard` guardrail observation. Full demo with two LLMs: `python examples/agent_with_guard.py`.

**2. Batch scorer for any existing Langfuse project, with no code change.**

```bash
export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_BASE_URL=https://cloud.langfuse.com
botguard-langfuse-scorer --since-hours 168 --source generations --dry-run   # look first
botguard-langfuse-scorer --since-hours 24  --source generations              # write session scores
```

It reads LLM calls grouped by session (via `/api/public/v2/observations`) and writes the same session scores, plus `wasted_cost_usd`: money spent after the point where the guard would have stopped. Your traces need a session ID. Score IDs are fixed per session, so re-runs update rather than duplicate.

Tested with Langfuse Python SDK 5.3 against a local stand-in server. Not yet tested against a live Langfuse account.

## Test it yourself

```bash
pip install -e ".[dev,sim]"
python sim/simulate.py --mode mock      # template conversations, no API key
python sim/evaluate.py                  # report in results/report.md

export OPENAI_API_KEY=...               # any OpenAI-compatible provider: add --base-url
python sim/simulate.py --mode llm --n-bot 100 --n-human 0 --human-file my_real_chats.jsonl
python sim/evaluate.py
```

Human conversations should be **real** (export from your support tool or Langfuse), one per line:
`{"id": "c1", "turns": [{"role": "counterpart", "text": "hi i need...", "t": 0}, {"role": "agent", "text": "...", "t": 1.4}]}`

### Results so far (template data, seed 7)

| | Result |
| --- | --- |
| Bot pairs identified | 89% |
| Plain polite bot loops stopped | 100%, median at turn 12 |
| Bots faking human delays, no self-declaration | 37% stopped, 63% escalated (loop ends, but bot not recognised) |
| Humans wrongly flagged / wrapped up / stopped | 0% / 0% / 0% |
| Without timing (email) | 85% of bots identified, 1% of humans got a wrong wrap-up |

## Limits

- Bots that fake human delays and don't declare themselves are the hard case.
- Timing means nothing for email or queued channels: use `DetectorConfig(use_timing=False)`.
- Phrase lists are English-first, with a few Roman Urdu and Spanish examples.
- Thresholds are first guesses. Run in flag-only mode before letting `stop` act.

## Roadmap

- [ ] Evaluation on real LLM-to-LLM and real human conversations
- [ ] Cookbook notebook for the Langfuse docs
- [ ] Read agent identity signals when present (Web Bot Auth, Personal Agent Protocol)
- [ ] More languages; voice-channel thresholds
- [ ] Publish to PyPI

## Contributing

Real data is the most valuable contribution right now. See [CONTRIBUTING.md](CONTRIBUTING.md).

MIT licensed.
