"""Bounded DDS inbox processing before a single-threaded fusion publication."""


def drain_sensor_inputs(subscriptions, *, depth=10):
    """Apply queued samples, without dropping/relabeling them or waiting for new ones.

    Humble's executor visits ready timers before subscriptions. After a process
    pause that can publish a false stale frame while recent IMU samples are
    already in DDS. Use the same take operation as that executor, under its
    single-threaded callback group, before taking the publication timestamp.
    Limit work to each subscription's KEEP_LAST depth to avoid starvation when
    publishers continue sending. Normal executor callbacks can safely find an
    empty inbox afterwards; a DDS sample is taken exactly once.
    """
    counts = []
    for subscription in subscriptions:
        count = 0
        for _ in range(depth):
            with subscription.handle:
                item = subscription.handle.take_message(subscription.msg_type, subscription.raw)
            if item is None:
                break
            subscription.callback(item[0])
            count += 1
        counts.append(count)
    return counts
