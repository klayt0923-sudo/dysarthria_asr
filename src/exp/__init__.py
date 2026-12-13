"""Experiment runners (Gate B smoke and, later, the full EXP001 matrix).

Nothing here may be imported by ``src.eval`` or ``src.audits``: experiment code
depends on the frozen evaluation code, never the other way round.
"""

__all__ = ["gate_b_smoke"]
