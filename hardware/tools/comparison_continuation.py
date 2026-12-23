"""One-shot continuation after a normally completed comparison trial."""
from __future__ import annotations

import json
from pathlib import Path


def verify_predecessor(folder, config):
    from run_closed_loop_comparison import normal_completion
    folder = Path(folder).resolve()
    if not normal_completion(folder):
        raise ValueError('上一组未正常完成或未确认零输出，禁止自动接续')
    manifest = json.loads((folder/'manifest.json').read_text())
    if manifest.get('polyline') != config:
        raise ValueError('自动接续必须使用上一组相同的折线配置')
    return folder


class AutomaticContinuation:
    """Requires continuous readiness; any operator input cancels auto-start."""
    def __init__(self, stable_sec=2., timeout_sec=30.):
        self.stable_sec = stable_sec
        self.timeout_sec = timeout_sec
        self.started = None
        self.ready_since = None
        self.finished = False
        self.cancelled = None

    def tick(self, now, *, ready, neutral, start_pressed):
        if self.finished:return False
        if self.started is None:self.started = now
        if start_pressed or not neutral:
            self.cancelled = '手柄输入取消自动接续，请保持停用'
        elif now-self.started >= self.timeout_sec:
            self.cancelled = '自动接续等待就绪超时，保持停用'
        if self.cancelled:
            self.finished = True
            return False
        if not ready:
            self.ready_since = None
            return False
        if self.ready_since is None:self.ready_since = now
        if now-self.ready_since < self.stable_sec:return False
        self.finished = True
        return True

    def apply_gate(self, gate, command, healthy, can_arm, requested):
        was_armed = gate.armed
        gate.tick(command, healthy, can_arm)
        if self.cancelled:
            gate.stop()
        elif requested:
            gate.armed = bool(healthy and can_arm and gate.neutral_seen
                              and command.neutral() and not command.start)
        elif not was_armed:
            # Physical Start can stop automatic execution, never rearm it.
            gate.armed = False
