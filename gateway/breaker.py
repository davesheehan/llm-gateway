import time


class Breaker:
    """Opens after `threshold` failures in a row; after `cooldown` seconds lets one trial request through.

    Kept per gateway on purpose: one gateway's network trouble shouldn't cut off a provider for the others.
    """

    def __init__(self, threshold=3, cooldown=30, clock=time.monotonic):
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures, self.retry_at = 0, 0

    @property
    def open(self):
        return self.failures >= self.threshold

    def allow(self):
        if not self.open:
            return True
        if self.clock() >= self.retry_at:
            self.retry_at = self.clock() + self.cooldown  # others wait while the trial runs
            return True
        return False

    def record(self, ok):
        self.failures = 0 if ok else self.failures + 1
        if self.open:
            self.retry_at = self.clock() + self.cooldown
