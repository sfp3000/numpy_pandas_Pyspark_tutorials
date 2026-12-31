"""Listener (API version 3) that flags slow tests.

    robot --listener "listeners/SlowTestListener.py;20" tests

A test that runs longer than the threshold (seconds) gets the tag 'slow' in the results and a
warning in the console and log, so creeping run times show up in the report's tag statistics.
"""

from robot.api import logger


class SlowTestListener:
    ROBOT_LISTENER_API_VERSION = 3

    def __init__(self, threshold="20"):
        self.threshold = float(threshold)

    def end_test(self, data, result):
        seconds = result.elapsed_time.total_seconds()
        if seconds > self.threshold:
            result.tags.add("slow")
            logger.warn(f"Slow test ({seconds:.1f}s, limit {self.threshold:.0f}s): {result.full_name}")
