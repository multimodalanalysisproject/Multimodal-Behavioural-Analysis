"""Logging configuration. One consistent format, request IDs added by middleware."""

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Keep third-party chatter down; our own loggers use the "mba" namespace.
    logging.getLogger("pymongo").setLevel(logging.WARNING)
