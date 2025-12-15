# model.py
# Data model and continuity/export logic

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np
from bezier_math import (
    bezier_cubic,
    bezier_cubic_derivative,
    bezier_cubic_second_derivative,
    curvature_at_u,
    find_u_for_t_local,
)

@dataclass
class ControlPoint:
    x: float  # normalized in segment [0..1]
    y: float

@dataclass
class Segment:
    p0: ControlPoint
    p1: ControlPoint
    p2: ControlPoint
    p3: ControlPoint

    def copy(self):
        return Segment(
            ControlPoint(self.p0.x, self.p0.y),
            ControlPoint(self.p1.x, self.p1.y),
            ControlPoint(self.p2.x, self.p2.y),
            ControlPoint(self.p3.x, self.p3.y),
        )

@dataclass
class JunctionHandle:
    # Option B representation: offsets normalized relative to the adjacent segment duration
    left_offset: float   # in [-max_off, 0], p2_norm = 1 + left_offset
    left_y: float
    right_offset: float  # in [0, max_off], p1_norm = right_offset
    right_y: float
    level: str = "G1"    # "G0", "G1", or "G2"

@dataclass
class PlannerModel:
    segments: List[Segment] = field(default_factory=list)
    junction_times: List[float] = field(default_factory=lambda: [0.0, 1.0])  # length = n_segments + 1
    junction_handles: List[JunctionHandle] = field(default_factory=list)
    max_handle_offset: float = 0.4

    def normalize_junctions(self):
        n = len(self.segments)
        # ensure junction_times length
        while len(self.junction_times) < n + 1:
            self.junction_times.append(self.junction_times[-1] if self.junction_times else 1.0)
        while len(self.junction_times) > n + 1:
            self.junction_times.pop()
        # keep endpoints consistent
        T = float(self.junction_times[-1])
        self.junction_times[0] = 0.0
        self.junction_times[-1] = T
        for i in range(1, len(self.junction_times) - 1):
            lo = self.junction_times[i - 1] + 1e-6
            hi = self.junction_times[i + 1] - 1e-6
            self.junction_times[i] = max(lo, min(self.junction_times[i], hi))

    def normalize_handles(self):
        n = len(self.segments)
        needed = max(0, n - 1)
        while len(self.junction_handles) < needed:
            # initialize handles near the junction using neighbor Ys
            idx = len(self.junction_handles)
            j = idx + 1
            left_y = self.segments[j - 1].p3.y if j - 1 >= 0 else 0.0
            right_y = self.segments[j].p0.y if j < len(self.segments) else left_y
            self.junction_handles.append(JunctionHandle(-0.25, left_y, 0.25, right_y, "G1"))
        while len(self.junction_handles) > needed:
            self.junction_handles.pop()

    def get_seg_durations(self) -> List[float]:
        self.normalize_junctions()
        return [self.junction_times[i+1] - self.junction_times[i] for i in range(len(self.segments))]

    def get_segment_ctrls(self, seg_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (x_ctrl_abs, y_ctrl, x_ctrl_seconds_relative) for given segment index.
        - x_ctrl_abs: absolute times for control points (in seconds)
        - y_ctrl: control y values
        - x_ctrl_sec: control x in seconds relative to segment start [0..seg_dur]
        """
        n = len(self.segments)
        assert 0 <= seg_idx < n
        seg = self.segments[seg_idx]
        seg_start = self.junction_times[seg_idx]
        seg_dur = self.junction_times[seg_idx+1] - seg_start

        # determine p1 and p2 mapping (may come from junction_handles)
        if seg_idx > 0:
            p1_norm = self.junction_handles[seg_idx-1].right_offset
            p1_y = self.junction_handles[seg_idx-1].right_y
        else:
            p1_norm = seg.p1.x
            p1_y = seg.p1.y

        if seg_idx < n-1:
            p2_norm = 1.0 + self.junction_handles[seg_idx].left_offset
            p2_y = self.junction_handles[seg_idx].left_y
        else:
            p2_norm = seg.p2.x
            p2_y = seg.p2.y

        p0_x = seg_start + 0.0 * seg_dur
        p1_x = seg_start + p1_norm * seg_dur
        p2_x = seg_start + p2_norm * seg_dur
        p3_x = seg_start + seg_dur

        x_ctrl_abs = np.array([p0_x, p1_x, p2_x, p3_x], dtype=float)
        y_ctrl = np.array([seg.p0.y, p1_y, p2_y, seg.p3.y], dtype=float)
        x_ctrl_seconds = np.array([0.0, p1_norm * seg_dur, p2_norm * seg_dur, seg_dur], dtype=float)
        return x_ctrl_abs, y_ctrl, x_ctrl_seconds

    def add_segment(self):
        # append a new segment that continues last value
        last = self.segments[-1]
        end = last.p3.y
        new = Segment(ControlPoint(0.0, end), ControlPoint(0.25, end), ControlPoint(0.75, end), ControlPoint(1.0, end))
        self.segments.append(new)
        # add junction time halfway before final endpoint
        if len(self.junction_times) >= 2:
            self.junction_times.insert(-1, 0.5 * (self.junction_times[-2] + self.junction_times[-1]))
        else:
            self.junction_times = [0.0, float(self.junction_times[-1])]
        self.normalize_handles()

    def delete_last_segment(self):
        if len(self.segments) <= 1:
            return False
        self.segments.pop()
        if len(self.junction_times) >= 2:
            self.junction_times.pop(-2)
        if self.junction_handles:
            self.junction_handles.pop()
        return True

    def enforce_continuity_all(self):
        self.normalize_junctions(); self.normalize_handles()
        n = len(self.segments)
        if n < 2:
            return
        seg_durs = self.get_seg_durations()
        for k, jh in enumerate(self.junction_handles):
            lvl = jh.level if jh.level else "G1"
            if lvl == "G0":
                continue
            if lvl == "G1":
                self._apply_G1(k, seg_durs)
            elif lvl == "G2":
                self._apply_G2(k, seg_durs)

    def _apply_G1(self, k: int, seg_durs: List[float]):
        """
        Enforce tangent continuity at junction k (junction index j = k+1).
        Adjust junction handles' Ys to average the left/right velocities.
        """
        j = k + 1
        left_idx = j - 1
        right_idx = j
        seg_a = self.segments[left_idx]
        seg_b = self.segments[right_idx]
        dur_a = seg_durs[left_idx]
        dur_b = seg_durs[right_idx]
        left_off = self.junction_handles[k].left_offset
        right_off = self.junction_handles[k].right_offset
        y_left = self.junction_handles[k].left_y
        y_right = self.junction_handles[k].right_y

        dx_a = max(1e-12, (-left_off) * dur_a)   # p3 - p2 in seconds; left_off <= 0
        dx_b = max(1e-12, (right_off) * dur_b)   # p1 - p0 in seconds; right_off >= 0

        vel_a = (seg_a.p3.y - y_left) / dx_a if abs(dx_a) > 1e-12 else 0.0
        vel_b = (y_right - seg_b.p0.y) / dx_b if abs(dx_b) > 1e-12 else 0.0
        avg = 0.5 * (vel_a + vel_b)

        # set new Ys to achieve avg velocities
        self.junction_handles[k].right_y = seg_b.p0.y + avg * dx_b
        self.junction_handles[k].left_y = seg_a.p3.y - avg * dx_a

    def _apply_G2(self, k: int, seg_durs: List[float]):
        """
        Attempt to enforce curvature continuity at junction k by adjusting junction handle Ys.
        Uses a small iterative finite-difference scheme.
        """
        j = k + 1
        left_idx = j - 1
        right_idx = j
        seg_a = self.segments[left_idx]
        seg_b = self.segments[right_idx]
        dur_a = seg_durs[left_idx]
        dur_b = seg_durs[right_idx]

        # build control arrays for curvature evaluation
        p1_norm_a = seg_a.p1.x if left_idx == 0 else self.junction_handles[left_idx - 1].right_offset
        p2_norm_a = 1.0 + self.junction_handles[k].left_offset
        x_ctrl_a = np.array([0.0, p1_norm_a * dur_a, p2_norm_a * dur_a, dur_a], dtype=float)
        y_ctrl_a = np.array([
            seg_a.p0.y,
            seg_a.p1.y if left_idx == 0 else self.junction_handles[left_idx - 1].right_y,
            self.junction_handles[k].left_y,
            seg_a.p3.y
        ], dtype=float)

        p1_norm_b = self.junction_handles[k].right_offset
        p2_norm_b = seg_b.p2.x if right_idx == len(self.segments) - 1 else 1.0 + self.junction_handles[right_idx].left_offset
        x_ctrl_b = np.array([0.0, p1_norm_b * dur_b, p2_norm_b * dur_b, dur_b], dtype=float)
        y_ctrl_b = np.array([
            seg_b.p0.y,
            self.junction_handles[k].right_y,
            seg_b.p2.y if right_idx == len(self.segments) - 1 else self.junction_handles[right_idx].left_y,
            seg_b.p3.y
        ], dtype=float)

        u_a = 0.95
        u_b = 0.05
        k_a = curvature_at_u(u_a, x_ctrl_a, y_ctrl_a)
        k_b = curvature_at_u(u_b, x_ctrl_b, y_ctrl_b)
        if np.isnan(k_a) or np.isnan(k_b):
            # fallback to G1
            self._apply_G1(k, seg_durs)
            return

        target = 0.5 * (k_a + k_b)
        max_iter = 12
        tol = 1e-6
        damp = 0.6
        for _ in range(max_iter):
            eps = 1e-4
            # left sensitivity (change left_y)
            y_ctrl_a_eps = y_ctrl_a.copy()
            y_ctrl_a_eps[2] += eps
            k_a_eps = curvature_at_u(u_a, x_ctrl_a, y_ctrl_a_eps)
            sens_a = (k_a_eps - k_a) / eps if not np.isnan(k_a_eps) else 0.0
            # right sensitivity (change right_y)
            y_ctrl_b_eps = y_ctrl_b.copy()
            y_ctrl_b_eps[1] += eps
            k_b_eps = curvature_at_u(u_b, x_ctrl_b, y_ctrl_b_eps)
            sens_b = (k_b_eps - k_b) / eps if not np.isnan(k_b_eps) else 0.0

            if abs(sens_a) < 1e-12 and abs(sens_b) < 1e-12:
                self._apply_G1(k, seg_durs)
                return

            err_a = target - k_a
            err_b = target - k_b
            dp2 = (err_a / sens_a) if abs(sens_a) >= 1e-12 else 0.0
            dp1 = (err_b / sens_b) if abs(sens_b) >= 1e-12 else 0.0

            max_step = 0.5
            dp2 = np.clip(dp2 * damp, -max_step, max_step)
            dp1 = np.clip(dp1 * damp, -max_step, max_step)

            # apply
            self.junction_handles[k].left_y += dp2
            self.junction_handles[k].right_y += dp1

            # recompute control arrays and curvature
            y_ctrl_a[2] = self.junction_handles[k].left_y
            y_ctrl_b[1] = self.junction_handles[k].right_y
            k_a = curvature_at_u(u_a, x_ctrl_a, y_ctrl_a)
            k_b = curvature_at_u(u_b, x_ctrl_b, y_ctrl_b)

            if np.isnan(k_a) or np.isnan(k_b):
                break
            if abs(k_a - k_b) < tol:
                break
            target = 0.5 * (k_a + k_b)

    def export_samples(self, total_duration: float, dt: float, mode: str = "angle") -> List[float]:
        """
        Sample the motion (angle or velocity) from t=0..total_duration at step dt.
        mode in {"angle","velocity"}.
        """
        if dt <= 0:
            raise ValueError("dt must be > 0")
        total_steps = int(np.floor(total_duration / dt)) + 1
        times = [i * dt for i in range(total_steps)]
        samples = []
        self.normalize_junctions()
        self.normalize_handles()
        n = len(self.segments)
        if n == 0:
            return samples
        seg_durs = self.get_seg_durations()
        for t_req in times:
            seg_idx = max(0, min(n - 1, np.searchsorted(self.junction_times, t_req, side="right") - 1))
            seg_start = self.junction_times[seg_idx]
            seg_dur = seg_durs[seg_idx]
            t_local = t_req - seg_start
            # build x_ctrl_seconds for this segment
            # p1/p2 mapping as above
            if seg_idx > 0:
                p1_norm = self.junction_handles[seg_idx - 1].right_offset
                p1_y = self.junction_handles[seg_idx - 1].right_y
            else:
                p1_norm = self.segments[seg_idx].p1.x
                p1_y = self.segments[seg_idx].p1.y
            if seg_idx < n - 1:
                p2_norm = 1.0 + self.junction_handles[seg_idx].left_offset
                p2_y = self.junction_handles[seg_idx].left_y
            else:
                p2_norm = self.segments[seg_idx].p2.x
                p2_y = self.segments[seg_idx].p2.y
            x0, x1, x2, x3 = 0.0, p1_norm * seg_dur, p2_norm * seg_dur, seg_dur
            if t_local <= min(x0, x3):
                u = 0.0
            elif t_local >= max(x0, x3):
                u = 1.0
            else:
                u = find_u_for_t_local([x0, x1, x2, x3], t_local)
            y0 = self.segments[seg_idx].p0.y
            y1 = p1_y
            y2 = p2_y
            y3 = self.segments[seg_idx].p3.y
            if mode == "angle":
                val = bezier_cubic(u, y0, y1, y2, y3)
            else:
                dy = bezier_cubic_derivative(u, y0, y1, y2, y3)
                dx = bezier_cubic_derivative(u, x0, x1, x2, x3)
                val = float("nan") if abs(dx) < 1e-12 else (dy / dx)
            samples.append(val)
        return samples