"""DSR research source tree (pure-text, no audio / weights / caches).

Day-0 audit code lives in ``src.audits``; the remaining packages are reserved
for the experiment proper and are intentionally empty at bootstrap time.
"""

__all__ = ["audits", "data", "models", "eval"]
