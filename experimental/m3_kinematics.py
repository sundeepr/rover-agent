"""RoArm-M3 kinematics for VR teleop: forward kinematics and a damped-least-squares IK.

The joint tree is transcribed from the sim model in
roarm-imitation-learning/third_party/lerobot_robot_roarm_m3/sim/roarm_m3_gripper_b.xml
(Waveshare's URDF numbers, gripper B tool point), with the meshes removed: the IK only
needs joint axes, offsets and the tool point, so this module needs no STL files.

Arm joints, in firmware order (all angles in this module are RADIANS):
    0 base   1 shoulder   2 elbow   3 wrist tilt   4 wrist roll
The gripper is not part of the IK.

UNVERIFIED AGAINST HARDWARE: whether the firmware's zero for each joint matches the
sim model's zero (and its sign) is only checked by comparing FK against the arm's own
T:105 feedback. experimental/m3_link_test.py does that comparison; `Q_SIGN` and
`Q_OFFSET_RAD` below exist so a mismatch can be corrected in one place.

IK strategy (5 joints cannot hold a full 6-DoF pose):
    * position of the tool point is the primary task, solved with damped least squares;
    * orientation is a secondary task solved inside the null space of the position task,
      so an orientation the wrist cannot reach never drags the position off target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

N_JOINTS = 5
JOINT_NAMES = ("base", "shoulder", "elbow", "wrist_tilt", "wrist_roll")

# Firmware -> sim convention. Verify with m3_link_test.py (FK vs T:105 x/y/z).
Q_SIGN = np.ones(N_JOINTS)
Q_OFFSET_RAD = np.zeros(N_JOINTS)

# Conservative joint limits (rad): the intersection of the vendored follower's limits
# (roarm_m3_follower.py ANGLES_MIN/MAX, wrist roll held to +-90 deg for the gripper
# cables) and the sim model's actuator ranges.
_DEG = math.pi / 180.0
DEFAULT_LIMITS_RAD = np.array([
    [-180.0 * _DEG, 180.0 * _DEG],    # base
    [-110.0 * _DEG, 90.0 * _DEG],     # shoulder
    [0.0 * _DEG, 190.0 * _DEG],       # elbow (measured: hardware never goes below ~0 deg; the old -64.7 let the model hyper-extend where the real arm stalls)
    [-110.0 * _DEG, 90.0 * _DEG],     # wrist tilt
    [-105.0 * _DEG, 105.0 * _DEG],    # wrist roll
])

# Home pose: upright "L". Upper arm straight up (shoulder 0), forearm level and pointing forward
# (elbow 90 deg), base, wrist tilt and roll 0. Same as the SDK's move_init pose. It replaced the
# folded pose (shoulder -90, elbow 180), where the elbow and tilt servos ran at a high load.
HOME_Q_RAD = np.array([0.0, 0.0, math.pi / 2.0, 0.0, 0.0])

# Kinematic tree from the sim MJCF (metres, wxyz quaternions), no geometry.
_MJCF = """
<mujoco model="roarm_m3_kin">
  <compiler angle="radian"/>
  <worldbody>
    <body name="link1" pos="0 0 0.0711">
      <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
      <joint name="j_base" axis="0 0 1" range="{r0}"/>
      <body name="link2" pos="0 0 0.051959" quat="0.499998 -0.5 -0.5 -0.500002">
        <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="j_shoulder" axis="0 0 1" range="{r1}"/>
        <body name="link3" pos="0.236815 0.030002 0" quat="0.707105 0 0 0.707108">
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
          <joint name="j_elbow" axis="0 0 1" range="{r2}"/>
          <body name="link4" pos="0 -0.144586 0">
            <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
            <joint name="j_tilt" axis="0 0 1" range="{r3}"/>
            <site name="wrist" pos="0 0 0" size="0.005"/>
            <body name="link5" pos="0.015147 -0.053653 0" quat="0.499998 0.5 0.5 -0.500002">
              <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
              <joint name="j_roll" axis="0 0 1" range="{r4}"/>
              <body name="gb_root" pos="0.01399 -0.282099 -0.492452" quat="0 0 0.7071 0.7071">
                <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
                <site name="tcp" pos="0.013989 0.567 0.27435" size="0.003"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_negQuat(out, np.asarray(q, float))
    return out


def rotvec_error(target_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking `current` to `target` (shortest way)."""
    delta = quat_mul(target_quat, quat_conj(current_quat))
    if delta[0] < 0.0:
        delta = -delta
    out = np.zeros(3)
    mujoco.mju_quat2Vel(out, delta, 1.0)
    return out


@dataclass
class IkConfig:
    lam_pos: float = 0.02          # base damping on the position solve (m-ish units)
    lam_pos_max: float = 0.15      # extra damping added as the position Jacobian degenerates
    sigma_ref: float = 0.08        # singular value (m/rad) below which damping ramps up
    lam_rot: float = 0.10
    rot_gain: float = 1.0          # fraction of the orientation error attempted per step
    rot_blend_m: float = 0.03      # position error (m) at which orientation is fully off
    lam_proj: float = 0.003        # damping of the null-space projector (keep small)
    max_dq_rad: float = 0.06       # per-call joint step cap (e.g. 0.06 rad at 100 Hz = 6 rad/s)
    max_dq_rad_wrist: float = 0.15
    # Decoupled solve: base/shoulder/elbow (3 joints, 3 unknowns) own the tool position and the
    # two wrist joints own orientation, so a wrist twist never drags the position around and the
    # arm joints no longer wander while the wrist is busy. False = the older coupled solve.
    decoupled: bool = True


@dataclass
class IkResult:
    q: np.ndarray
    pos_error_m: float
    rot_error_rad: float
    singularity: float             # 0 (healthy) .. 1 (degenerate position Jacobian)
    at_limit: bool = False


class M3Kinematics:
    def __init__(self, limits_rad: np.ndarray | None = None, cfg: IkConfig | None = None):
        self.limits = np.array(DEFAULT_LIMITS_RAD if limits_rad is None else limits_rad, float)
        self.cfg = cfg or IkConfig()
        r = [f"{lo:.6f} {hi:.6f}" for lo, hi in self.limits]
        self.model = mujoco.MjModel.from_xml_string(
            _MJCF.format(r0=r[0], r1=r[1], r2=r[2], r3=r[3], r4=r[4]))
        self.data = mujoco.MjData(self.model)
        self._tcp = self.model.site("tcp").id
        self._wrist = self.model.site("wrist").id
        assert self.model.nq == N_JOINTS

    # ---- conventions -------------------------------------------------------------
    @staticmethod
    def from_firmware(q_fw: np.ndarray) -> np.ndarray:
        return (np.asarray(q_fw, float) - Q_OFFSET_RAD) * Q_SIGN

    @staticmethod
    def to_firmware(q_sim: np.ndarray) -> np.ndarray:
        return np.asarray(q_sim, float) * Q_SIGN + Q_OFFSET_RAD

    # ---- kinematics --------------------------------------------------------------
    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[:] = np.asarray(q, float)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)   # needed for site Jacobians

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tool point position (m, arm base frame) and orientation (wxyz)."""
        self._set(q)
        pos = self.data.site_xpos[self._tcp].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._tcp])
        return pos, quat

    def fk_matrix(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tool point position (m) and tool rotation matrix (3x3, columns = tool axes in base frame)."""
        self._set(q)
        return self.data.site_xpos[self._tcp].copy(), self.data.site_xmat[self._tcp].reshape(3, 3).copy()

    def wrist_pos(self, q: np.ndarray) -> np.ndarray:
        """Position of the wrist tilt pivot: a sensible pivot for rotation-about-wrist."""
        self._set(q)
        return self.data.site_xpos[self._wrist].copy()

    def _jacobians(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self._tcp)
        return jp, jr

    # ---- IK ----------------------------------------------------------------------
    def step(self, q: np.ndarray, target_pos: np.ndarray, target_quat: np.ndarray | None,
             dt_scale: float = 1.0) -> IkResult:
        """One IK step from `q` toward the target pose (decoupled or coupled, see IkConfig)."""
        if self.cfg.decoupled:
            return self._step_decoupled(q, target_pos, target_quat, dt_scale)
        return self._step_coupled(q, target_pos, target_quat, dt_scale)

    def _step_decoupled(self, q: np.ndarray, target_pos: np.ndarray,
                        target_quat: np.ndarray | None, dt_scale: float = 1.0) -> IkResult:
        """Wrist first, then arm:
          1. joints 3-4 take a damped least-squares step on the orientation error (whatever part
             of it two wrist joints can reach; the rest is simply left over),
          2. joints 0-2 take a damped least-squares step on the position error of the tool point
             measured AFTER that wrist move, so the wrist's own swing of the tool is compensated
             immediately. Position never uses the wrist joints.
        Same per-joint step caps as the coupled solve, scaled by `dt_scale`."""
        cfg = self.cfg
        q = np.asarray(q, float)
        cap = np.array([cfg.max_dq_rad] * 3 + [cfg.max_dq_rad_wrist] * 2) * dt_scale
        q1 = q.copy()

        if target_quat is not None:
            _, jr = self._jacobians(q)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._tcp])
            e_r = cfg.rot_gain * rotvec_error(target_quat, quat)
            jw = jr[:, 3:]
            dq_w = jw.T @ np.linalg.solve(jw @ jw.T + (cfg.lam_rot ** 2) * np.eye(3), e_r)
            ratio = float(np.max(np.abs(dq_w) / cap[3:]))
            if ratio > 1.0:
                dq_w = dq_w / ratio
            q1[3:] = q[3:] + dq_w

        jp, jr = self._jacobians(q1)
        pos = self.data.site_xpos[self._tcp].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._tcp])
        e_p = np.asarray(target_pos, float) - pos
        ja = jp[:, :3]
        sigma_min = float(np.linalg.svd(ja, compute_uv=False)[-1])
        sing = float(np.clip(1.0 - sigma_min / cfg.sigma_ref, 0.0, 1.0))
        lam_p = cfg.lam_pos + cfg.lam_pos_max * sing * sing
        dq_a = ja.T @ np.linalg.solve(ja @ ja.T + (lam_p ** 2) * np.eye(3), e_p)
        ratio = float(np.max(np.abs(dq_a) / cap[:3]))
        if ratio > 1.0:
            dq_a = dq_a / ratio
        q1[:3] = q[:3] + dq_a

        clipped = np.clip(q1, self.limits[:, 0], self.limits[:, 1])
        at_limit = bool(np.any(clipped != q1))
        e_r_out = rotvec_error(target_quat, quat) if target_quat is not None else np.zeros(3)
        return IkResult(
            q=clipped,
            pos_error_m=float(np.linalg.norm(e_p)),
            rot_error_rad=float(np.linalg.norm(e_r_out)),
            singularity=sing,
            at_limit=at_limit,
        )

    def _step_coupled(self, q: np.ndarray, target_pos: np.ndarray, target_quat: np.ndarray | None,
                      dt_scale: float = 1.0) -> IkResult:
        """One damped-least-squares step from `q` toward the target pose.

        The per-step joint caps in IkConfig are defined for a 100 Hz loop; pass
        `dt_scale = dt / 0.01` so the cap in rad/s stays the same at other loop rates."""
        cfg = self.cfg
        q = np.asarray(q, float)
        jp, jr = self._jacobians(q)
        pos, quat = self.data.site_xpos[self._tcp].copy(), np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._tcp])

        e_p = np.asarray(target_pos, float) - pos
        e_r = rotvec_error(target_quat, quat) if target_quat is not None else np.zeros(3)

        # Primary: position, adaptive damping from the smallest singular value of Jp.
        sv = np.linalg.svd(jp, compute_uv=False)
        sigma_min = float(sv[-1])
        sing = float(np.clip(1.0 - sigma_min / cfg.sigma_ref, 0.0, 1.0))
        lam_p = cfg.lam_pos + cfg.lam_pos_max * sing * sing
        jp_pinv = jp.T @ np.linalg.inv(jp @ jp.T + (lam_p ** 2) * np.eye(3))
        dq_p = jp_pinv @ e_p
        dq_s = np.zeros(N_JOINTS)

        # Secondary: orientation inside the null space of the position task. Its weight
        # ramps in only once the position error is small, so reaching the right place
        # always wins over reaching the right angle. The null-space projector uses a
        # much lighter damping than the step itself so it stays (nearly) exact.
        if target_quat is not None:
            w_rot = float(np.clip(1.0 - np.linalg.norm(e_p) / cfg.rot_blend_m, 0.0, 1.0))
            jp_pinv_proj = jp.T @ np.linalg.inv(jp @ jp.T + (cfg.lam_proj ** 2) * np.eye(3))
            null = np.eye(N_JOINTS) - jp_pinv_proj @ jp
            jr_n = jr @ null
            resid = w_rot * cfg.rot_gain * e_r - jr @ dq_p
            jr_n_pinv = jr_n.T @ np.linalg.inv(jr_n @ jr_n.T + (cfg.lam_rot ** 2) * np.eye(3))
            dq_s = null @ (jr_n_pinv @ resid)

        # Per-joint step caps (joints 0-2 slower than the wrist). The position step is
        # capped on its own; the orientation step only gets whatever headroom is left, so
        # a large orientation demand can never throttle the position correction.
        cap = np.array([cfg.max_dq_rad] * 3 + [cfg.max_dq_rad_wrist] * 2) * dt_scale
        ratio = float(np.max(np.abs(dq_p) / cap))
        if ratio > 1.0:
            dq_p = dq_p / ratio
            dq_s = np.zeros(N_JOINTS)
        alpha = 1.0
        for i in range(N_JOINTS):
            if abs(dq_s[i]) > 1e-12:
                headroom = (cap[i] - dq_p[i] * np.sign(dq_s[i])) / abs(dq_s[i])
                alpha = min(alpha, max(headroom, 0.0))
        dq = dq_p + alpha * dq_s

        q_new = q + dq
        clipped = np.clip(q_new, self.limits[:, 0], self.limits[:, 1])
        at_limit = bool(np.any(clipped != q_new))
        return IkResult(
            q=clipped,
            pos_error_m=float(np.linalg.norm(e_p)),
            rot_error_rad=float(np.linalg.norm(e_r)),
            singularity=sing,
            at_limit=at_limit,
        )

    def solve(self, q0: np.ndarray, target_pos: np.ndarray, target_quat: np.ndarray | None,
              iters: int = 60, tol_m: float = 1e-4) -> IkResult:
        q = np.asarray(q0, float)
        result = self.step(q, target_pos, target_quat)
        for _ in range(iters - 1):
            if result.pos_error_m < tol_m:
                break
            result = self.step(result.q, target_pos, target_quat)
        return result
