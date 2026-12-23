"""Process-level configuration shared by task entry points."""

from __future__ import annotations


def threads_from_spec(spec: dict) -> None:
    from lunarpilot.training.common import configure_threads

    configure_threads(int(spec.get("threads", 1)))
