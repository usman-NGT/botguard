"""Individual signals. Each returns a number in [0, 1].

Design rule: no signal judges whether text "sounds like AI". Published studies show
AI-text detectors break under trivial edits, so we rely on behaviour instead:
what the other side says about itself, how fast it answers, and whether the
conversation is still making progress.
"""

from __future__ import annotations

import re
import statistics
from typing import Iterable, List, Sequence

# --- 1. Self-declaration ---------------------------------------------------
# EU AI Act Article 50 (applicable since 2 Aug 2026) requires chatbots and AI
# agents that talk to people to say they are AI, so compliant bots often announce
# themselves. Cheap and precise. Extend the list for your languages.
SELF_DECLARE_PATTERNS = [
    r"\bas an ai\b",
    r"\bi(?:'m| am) an? (?:ai|artificial intelligence|bot|chatbot|virtual|digital|automated)\b",
    r"\b(?:ai|virtual|digital|automated) (?:assistant|agent)\b",
    r"\bthis is an? (?:automated|ai)\b",
    r"\blanguage model\b",
    r"\bon behalf of (?:my|the|our) (?:user|client|customer|principal)\b",
    r"\bi(?:'m| am) (?:calling|writing|reaching out) on behalf of\b",
    r"\bpersonal (?:ai )?agent\b",
    # Roman Urdu / Spanish examples
    r"\bmain (?:aik|ek) (?:ai|bot)\b",
    r"\bsoy un (?:asistente virtual|bot|agente de ia)\b",
]
_SELF_DECLARE_RE = re.compile("|".join(SELF_DECLARE_PATTERNS), re.IGNORECASE)


def self_declared(text: str) -> float:
    return 1.0 if _SELF_DECLARE_RE.search(text or "") else 0.0


# --- 2. Courtesy-only turns --------------------------------------------------
# Bot-to-bot loops are mostly polite filler: thanks, you're welcome, anything else.
COURTESY_PATTERNS = [
    r"\bthank(?:s| you)\b", r"\byou(?:'re| are) (?:very )?welcome\b", r"\bmy pleasure\b",
    r"\bglad (?:i could|to) help\b", r"\bhappy to help\b", r"\banything else\b",
    r"\bhave a (?:great|wonderful|nice|good) (?:day|one|evening)\b", r"\btake care\b",
    r"\bdon'?t hesitate\b", r"\bfeel free\b", r"\blet me know\b", r"\bappreciate\b",
    r"\bno problem\b", r"\bgoodbye\b", r"\bbye\b", r"\bcheers\b", r"\bnoted\b",
    r"\bconfirm(?:ed|ing)?\b", r"\bperfect\b", r"\bwonderful\b",
]
_COURTESY_RE = re.compile("|".join(COURTESY_PATTERNS), re.IGNORECASE)


def courtesy_ratio(text: str) -> float:
    """Share of the message's sentences that are pure courtesy."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s]
    if not sentences:
        return 0.0
    hits = sum(1 for s in sentences if _COURTESY_RE.search(s))
    return hits / len(sentences)


# --- 3. Reply speed ----------------------------------------------------------
def chars_per_second(text: str, latency_s: float) -> float | None:
    """Typing speed implied by a reply. None when it can't be judged."""
    if latency_s is None or latency_s <= 0 or len(text or "") < 40:
        return None  # short replies ("ok") say nothing about speed
    return len(text) / latency_s


def speed_score(cps_values: Sequence[float], human_max_cps: float) -> float:
    """Share of judged replies that came faster than a fast human types."""
    vals = [v for v in cps_values if v is not None]
    if not vals:
        return 0.0
    return sum(1 for v in vals if v > human_max_cps) / len(vals)


# --- 4. Timing regularity ----------------------------------------------------
def regularity_score(latencies: Sequence[float]) -> float:
    """Humans pause unevenly (seconds to minutes); bots answer at a steady pace.
    Returns 1 for very regular timing, 0 for very irregular. Weak signal."""
    vals = [x for x in latencies if x and x > 0]
    if len(vals) < 3:
        return 0.0
    mean = statistics.fmean(vals)
    cv = statistics.pstdev(vals) / mean if mean else 0.0
    return max(0.0, 1.0 - cv)  # cv >= 1 -> 0


# --- 5. Progress (novelty) ---------------------------------------------------
STOPWORDS = set(
    """a an the and or but if then so to of in on at for from by with about as is are was were be been
    being it its this that these those i you he she we they me him her us them my your our their mine
    yours do does did have has had will would can could should may might must shall not no yes ok okay
    just very really also too all any some there here what which who whom when where why how please
    thank thanks welcome great glad happy help again sure""".split()
)
_WORD_RE = re.compile(r"[a-z0-9']+")


def content_tokens(text: str) -> set:
    return {w for w in _WORD_RE.findall((text or "").lower()) if len(w) > 2 and w not in STOPWORDS}


def novelty(text: str, history: Iterable[str]) -> float:
    """Share of this message's content words not seen in recent history.
    1.0 = all new information, 0.0 = nothing new."""
    toks = content_tokens(text)
    if not toks:
        return 0.0  # pure filler carries no new information
    seen: set = set()
    for h in history:
        seen |= content_tokens(h)
    return len(toks - seen) / len(toks)


def max_similarity(text: str, history: Iterable[str]) -> float:
    """Highest Jaccard similarity with any recent message (near-duplicates)."""
    a = content_tokens(text)
    best = 0.0
    for h in history:
        b = content_tokens(h)
        if a or b:
            best = max(best, len(a & b) / len(a | b) if (a | b) else 0.0)
    return best


def stalled(text: str, history: List[str], novelty_floor: float, dup_ceiling: float) -> bool:
    """A turn 'stalls' if it adds almost nothing new or repeats a recent message."""
    return (
        novelty(text, history) < novelty_floor
        or max_similarity(text, history) > dup_ceiling
        or courtesy_ratio(text) >= 0.75
    )
