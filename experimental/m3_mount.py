"""How an RoArm-M3 base is mounted, as a fixed rotation between the arm's own frame and the room.

Arm frame: x forward, y left, z up out of the base plate (the frame the kinematics and the firmware
use). Room frame: x forward (the way the operator and the arms face), y left, z up.

pitch_deg = 0   the base lies flat on a table (arm z = room z).
pitch_deg = 90  the base is rolled forward: the arm's front (x) points DOWN at the table and the
                plate's outward direction (z) points forward, e.g. arms hanging from a bar.
Positive pitch tips the arm's front downward.
"""

from __future__ import annotations

import math

import numpy as np


def mount_matrix(pitch_deg: float) -> np.ndarray:
    """Columns are the arm's x, y, z axes written in the room frame (so room = R @ arm)."""
    p = math.radians(pitch_deg)
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def calibration_for_mount(default_r_calib, pitch_deg: float) -> list:
    """Headset frame -> arm frame, for a mounted base. DEFAULT_R_CALIB maps the headset to the room
    axes as seen by an upright arm; the mount then expresses room vectors in the arm's frame."""
    return (mount_matrix(pitch_deg).T @ np.asarray(default_r_calib, float)).tolist()
