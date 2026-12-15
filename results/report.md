# Bot-on-the-other-end detector: evaluation

Data: `data/conversations.jsonl` (400 conversations)

> **Mock data.** Both sides were written from templates, so these numbers only show the
> pipeline works. They are not evidence. Use `--mode llm` and real human logs for that.

## Bot-to-bot conversations

| Measure | Value |
| --- | --- |
| Conversations | 200 |
| Identified as bot (flagged or stopped) | 89.0% |
| Stopped | 64.5% |
| Median turn of stop | 12 |
| Turns saved | 3361 of 6440 |
| Cost saved | $0.4732 of $0.9464 |

## Human conversations

| Measure | Value |
| --- | --- |
| Conversations | 200 |
| Wrongly flagged as bot | 0.0% |
| Wrongly sent a wrap-up | 0.0% |
| Wrongly stopped (must be ~0) | 0.0% |
| Escalated to a person (stuck humans) | 2.0% |

## By scenario

| Scenario | Label | n | Flagged or stopped | Stopped | Escalated | Median stop turn |
| --- | --- | --- | --- | --- | --- | --- |
| bot_clean_close | bot | 52 | 94.2% | 0.0% | 0.0% | - |
| bot_humanized_loop | bot | 30 | 36.7% | 36.7% | 63.3% | 12 |
| bot_loop | bot | 118 | 100.0% | 100.0% | 0.0% | 12.0 |
| human_frustrated | human | 40 | 0.0% | 0.0% | 10.0% | - |
| human_normal | human | 160 | 0.0% | 0.0% | 0.0% | - |

## Threshold sweep (peak bot_likelihood)

| Threshold | Bots caught | Humans wrongly flagged |
| --- | --- | --- |
| 0.3 | 96.0% | 0.0% |
| 0.4 | 89.0% | 0.0% |
| 0.5 | 89.0% | 0.0% |
| 0.6 | 89.0% | 0.0% |
| 0.7 | 89.0% | 0.0% |
| 0.8 | 75.5% | 0.0% |
| 0.9 | 39.5% | 0.0% |
