"""Scheduler module: reminders plus an extensible job kind.

The loop, the store and the cadence parser live in ``lumen.core.schedule``.
This module stays the activation entry point the runtime loads.
"""

from lumen.core.schedule import (
    KNOWN_CHANNELS,
    MODULE_NAME,
    SWEEP_INTERVAL_SECONDS,
    WEEKDAYS,
    ExtensibleScheduler,
    ScheduleHandlerRegistry,
    SchedulerRuntime,
    activate,
    deactivate,
)

__all__ = [
    "KNOWN_CHANNELS",
    "MODULE_NAME",
    "SWEEP_INTERVAL_SECONDS",
    "WEEKDAYS",
    "ExtensibleScheduler",
    "ScheduleHandlerRegistry",
    "SchedulerRuntime",
    "activate",
    "deactivate",
]
