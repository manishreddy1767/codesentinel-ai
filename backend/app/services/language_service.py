"""Backwards-compatible import for callers of the snippet detector."""
from app.language_registry import detect_language

__all__ = ["detect_language"]
