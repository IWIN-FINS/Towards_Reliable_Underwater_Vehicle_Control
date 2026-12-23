"""Verified handoff PID factory for the shared guarded tracking host."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

HANDOFF = Path(__file__).resolve().parents[2] / 'hardware-pid-handoff'


def verify_handoff():
    manifest = json.loads((HANDOFF / 'MANIFEST.json').read_text())
    for name, expected in manifest.items():
        path = (HANDOFF / name).resolve()
        if not path.is_relative_to(HANDOFF.resolve()):
            raise ValueError('PID handoff path outside package')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('PID handoff hash mismatch: ' + name)
    return [HANDOFF / 'MANIFEST.json', *(HANDOFF / name for name in manifest)]


SOURCES = verify_handoff()
# The reviewed adapter itself pins the unchanged SMC interface. Its algorithm
# remains in the handoff package; do not replace SMC or copy a second PID law.
sys.path.insert(0, str(HANDOFF))
try:
    _spec = importlib.util.spec_from_file_location('hardware_pid_adapter', HANDOFF / 'pid_hardware.py')
    _adapter = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_adapter)
finally:
    sys.path.remove(str(HANDOFF))
PIDController = _adapter.PIDController
