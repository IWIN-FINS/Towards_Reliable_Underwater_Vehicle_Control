"""Bounded timing observations; never changes filter or freshness decisions."""
from functools import wraps
import gc
import time


class RuntimeDiagnostics:
    def __init__(self):
        self.calls = {}
        self.slow_events = []
        self.gc_count = 0
        self.gc_max_ms = 0.
        self.gc_last_ms = 0.
        self.gc_generation = None
        self._gc_started = None
        self._monitoring = False

    def monitor_gc(self):
        if not self._monitoring:
            gc.callbacks.append(self._on_gc)
            self._monitoring = True

    def _on_gc(self, phase, info):
        if phase == 'start':
            self._gc_started = time.monotonic()
        elif self._gc_started is not None:
            self.gc_count += 1
            self.gc_last_ms = (time.monotonic() - self._gc_started) * 1000
            self.gc_max_ms = max(self.gc_max_ms, self.gc_last_ms)
            self.gc_generation = info['generation']
            self._gc_started = None

    def close(self):
        if self._monitoring:
            gc.callbacks.remove(self._on_gc)
            self._monitoring = False

    def wrap(self, name, callback):
        @wraps(callback)
        def measured(*args, **kwargs):
            started = time.monotonic()
            cpu = time.thread_time()
            record = self.calls.setdefault(name, dict(count=0, last_ms=0., max_ms=0.,
                last_cpu_ms=0., max_gap_ms=0., last_start=None))
            if record['last_start'] is not None:
                record['max_gap_ms'] = max(record['max_gap_ms'],
                    (started - record['last_start']) * 1000)
            record['last_start'] = started
            try:
                return callback(*args, **kwargs)
            finally:
                elapsed = (time.monotonic() - started) * 1000
                record['count'] += 1
                record['last_ms'] = elapsed
                record['max_ms'] = max(record['max_ms'], elapsed)
                record['last_cpu_ms'] = (time.thread_time() - cpu) * 1000
                if elapsed >= 10.:
                    self.slow_events.append(dict(name=name, host_time_ns=time.time_ns(),
                        wall_ms=elapsed, thread_cpu_ms=record['last_cpu_ms']))
                    del self.slow_events[:-12]
        return measured

    def snapshot(self):
        return dict(callbacks={name:{key:value for key,value in record.items()
                                    if key != 'last_start'}
                               for name,record in self.calls.items()},
                    slow_events=list(self.slow_events),
                    gc=dict(count=self.gc_count, last_ms=self.gc_last_ms,
                            max_ms=self.gc_max_ms, last_generation=self.gc_generation))
