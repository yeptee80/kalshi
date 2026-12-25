"""Compatibility guard for projects upgrading from live/demo-capable builds.

This repository is paper-only. The class remains importable so callers fail
closed with a clear error instead of accidentally routing orders.
"""


class LiveExecutor:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "REFUSED: live and exchange-demo execution are disabled; "
            "this bot is paper-only"
        )

