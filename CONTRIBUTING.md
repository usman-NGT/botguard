# Contributing

Thanks for helping. The most useful contributions right now:

1. **Real data.** Run `sim/simulate.py --mode llm` against your provider, or score a week of your own
   Langfuse sessions with `botguard-langfuse-scorer --dry-run`, and open an issue with the numbers
   (no transcripts needed): how many sessions were flagged, how many were real bot loops, any false alarms.
2. **Languages.** Add self-declaration and courtesy phrases for your language in `botguard/signals.py`,
   with a test in `tests/`.
3. **Channels.** Voice and email behave differently. Share thresholds that work for you.

## Ground rules

- Open an issue before large changes.
- Every change to a signal or threshold needs a test, and must keep this test green:
  humans are never stopped (`test_normal_human_is_left_alone`, `test_stuck_human_is_escalated_not_stopped`).
- No "AI-text detector" signals: they are unreliable and cause false accusations.

## Setup

```bash
pip install -e ".[dev]"
pytest -q
```
