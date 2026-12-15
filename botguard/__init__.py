"""botguard: detect when your AI agent is talking to another bot and going nowhere."""

from .detector import BotLoopDetector, Decision, DetectorConfig, Turn

__all__ = ["BotLoopDetector", "Decision", "DetectorConfig", "Turn"]
__version__ = "0.1.0"
