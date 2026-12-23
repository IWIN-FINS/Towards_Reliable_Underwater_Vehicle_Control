"""Bounded sensor-time replay; publication projects a copy, never the history."""
from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class Event:
    key: tuple
    method: str
    args: tuple
    kwargs: dict
    source: str
    result: tuple = (False, None)
    after: object = None
    rate: float = 0.0
    accepted_times: dict = None


class FilterHistory:
    """Replay late measurements within lag_sec, including subsequent gates.

    IMU rate is held forward from its own sample time. Equal-time rate events
    precede measurements, and source names determine measurement tie ordering.
    Duplicate source/time events are ignored. Times at/before a pruned base are
    rejected: their historical prior can no longer be reconstructed.
    """
    def __init__(self, filter_, *, yaw=False, lag_sec=2.0, max_events=1000):
        self.current = filter_
        self.yaw = yaw
        self.lag_sec = lag_sec
        self.max_events = max_events
        self.base = deepcopy(filter_)
        self.base_rate = 0.0
        self.base_times = {}
        self.events = []
        self.replayed_events = 0
        self.rejected_old = 0
        self.duplicates = 0

    def _predict(self, filter_, stamp, rate):
        if self.yaw:
            filter_.predict(stamp, rate)
        else:
            filter_.predict(stamp)

    def add(self, stamp, source, method, *args, **kwargs):
        stamp = float(stamp)
        if not math.isfinite(stamp):
            raise ValueError('Nonfinite sensor time')
        # Validate before inserting: malformed data must not poison the replay
        # log, including events already accepted after the insertion time.
        if method not in (('rate', 'update') if self.yaw else ('update_indices',)):
            raise ValueError('Unsupported history event')
        if not all(np.isfinite(np.asarray(arg, dtype=float)).all() for arg in args):
            raise ValueError('Nonfinite sensor measurement')
        if method == 'update_indices':
            n = len(args[0])
            np.asarray(args[1], dtype=float).reshape(n)
            np.asarray(args[2], dtype=float).reshape(n, n)
            if any(i not in range(6) for i in args[0]):raise ValueError('Invalid state index')
        if ((self.base.last_time is not None and stamp <= self.base.last_time)
                or (self.current.last_time is not None
                    and stamp < self.current.last_time - self.lag_sec)):
            self.rejected_old += 1
            return False, None
        key = (stamp, 0 if method == 'rate' else 1, source)
        index = bisect_left([event.key for event in self.events], key)
        if index < len(self.events) and self.events[index].key == key:
            self.duplicates += 1
            return self.events[index].result
        event = Event(key, method, deepcopy(args), deepcopy(kwargs), source)
        self.events.insert(index, event)
        previous = self.events[index-1] if index else None
        state = deepcopy(previous.after if previous else self.base)
        rate = previous.rate if previous else self.base_rate
        times = dict(previous.accepted_times if previous else self.base_times)
        self.replayed_events += len(self.events) - index - 1
        for item in self.events[index:]:
            self._predict(state, item.key[0], rate)
            if item.method == 'rate':
                rate = float(item.args[0])
                item.result = (True, None)
            else:
                item.result = getattr(state, item.method)(*item.args, **item.kwargs)
            if item.result[0]:
                times[item.source] = item.key[0]
            item.after = deepcopy(state)
            item.rate = rate
            item.accepted_times = dict(times)
        self.current = state
        while self.events and (len(self.events) > self.max_events
                               or self.events[0].key[0] < state.last_time - self.lag_sec):
            old = self.events.pop(0)
            self.base, self.base_rate, self.base_times = old.after, old.rate, old.accepted_times
        return event.result

    def project(self, stamp):
        if self.current.last_time is not None and stamp < self.current.last_time:
            raise ValueError('Output time precedes sensor time')
        result = deepcopy(self.current)
        self._predict(result, stamp, self.events[-1].rate if self.events else self.base_rate)
        return result

    def accepted_time(self, source):
        times = self.events[-1].accepted_times if self.events else self.base_times
        return times.get(source)

    def diagnostics(self):
        return dict(events=len(self.events), replayed_events=self.replayed_events,
                    rejected_old=self.rejected_old, duplicates=self.duplicates,
                    sensor_time=self.current.last_time)
