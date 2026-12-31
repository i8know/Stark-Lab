import math
from dataclasses import dataclass

import numpy as np


@dataclass
class HandState:
    hand_id: int
    landmarks_px: list[tuple[float, float]]
    palm_center: tuple[float, float]
    pinching: bool
    pinch_pos: tuple[float, float]
    pinch_gap: float
    is_open_palm: bool
    is_pointing: bool
    index_tip: tuple[float, float]
    is_peace: bool
    peace_pos: tuple[float, float]


@dataclass
class StarkControlOutput:
    hands: list[HandState]
    mode_label: str = "HOLO-STANDBY"
    pointer_pos: tuple[float, float] | None = None
    palm_beam_origin: tuple[float, float] | None = None
    peace_progress: float = 0.0
    peace_pos: tuple[float, float] | None = None
    switch_model_triggered: bool = False
    explode_delta_event: str = ""  # "exploded" | "assembled" | ""
    angular_speed: float = 0.0


class StarkGestureController:
    """
    Studio-grade zero-conflict 3D Hologram Hand Controller v2:
    - 1-Hand Pinch & Drag  -> Smooth 360-degree 3D inertial rotation
    - 2-Hand Pinch         -> Real-time 3D Zoom + Roll + Spatial Grab/Move anywhere in room!
    - 2-Hand Open Palms    -> Spread apart = Exploded View (0..100%), pull together = Assemble!
    - 1-Hand Open Palm (when Palm Projector [P] ON) -> Levitates hologram above palm with projection beam!
    - 1-Hand Pointing      -> J.A.R.V.I.S. Component Scan & Diagnostic Target Lock (press [I] to Isolate!)
    - 1-Hand Peace Sign    -> Hold 0.48s to cycle all 5 3D Hologram Models hands-free!
    """

    def __init__(self):
        self._prev_hands: dict[int, HandState] = {}
        self._next_id = 0

        # Hologram 3D transform state (smoothly spring-damped & inertial)
        self.yaw: float = 0.35
        self.pitch: float = 0.18
        self.roll: float = 0.0
        self.vel_yaw: float = 0.32
        self.vel_pitch: float = 0.0
        self.scale: float = 1.0
        self.target_scale: float = 1.0
        self.explode: float = 0.0
        self.target_explode: float = 0.0
        self.offset_x: float = 0.0
        self.offset_y: float = 0.0
        self.target_offset_x: float = 0.0
        self.target_offset_y: float = 0.0

        # Interactive Lab Modes
        self.palm_projector_mode: bool = False
        self.isolated_part: str | None = None

        # Debounced gesture trackers
        self._rot_hand_id: int | None = None
        self._rot_last_pos: tuple[float, float] = (0.0, 0.0)
        self._rot_lost_since: float | None = None

        self._zoom_active: bool = False
        self._zoom_base_dist: float = 200.0
        self._zoom_base_scale: float = 1.0
        self._zoom_base_angle: float = 0.0
        self._zoom_base_roll: float = 0.0
        self._zoom_base_mid: tuple[float, float] = (0.0, 0.0)
        self._zoom_base_off: tuple[float, float] = (0.0, 0.0)
        self._zoom_lost_since: float | None = None

        self._explode_gesture_active: bool = False
        self._explode_base_dist: float = 200.0
        self._explode_base_val: float = 0.0
        self._last_explode_state_high: bool = False

        self._peace_since: float | None = None
        self._last_peace_switch: float = 0.0

    @staticmethod
    def _finger_extended(pts: list[tuple[float, float]], tip: int, pip: int, mcp: int) -> bool:
        wx, wy = pts[0]
        d_tip = math.hypot(pts[tip][0] - wx, pts[tip][1] - wy)
        d_pip = math.hypot(pts[pip][0] - wx, pts[pip][1] - wy)
        d_mcp = math.hypot(pts[mcp][0] - wx, pts[mcp][1] - wy)
        return d_tip > max(d_pip * 1.05, d_mcp * 1.18)

    @staticmethod
    def _pinch_gap_3d(lms) -> float:
        z0 = getattr(lms[0], "z", 0.0)
        z9 = getattr(lms[9], "z", 0.0)
        z4 = getattr(lms[4], "z", 0.0)
        z8 = getattr(lms[8], "z", 0.0)
        palm_3d = max(
            0.045,
            math.sqrt((lms[0].x - lms[9].x) ** 2 + (lms[0].y - lms[9].y) ** 2 + ((z0 - z9) * 0.55) ** 2),
        )
        d_pinch = math.sqrt((lms[4].x - lms[8].x) ** 2 + (lms[4].y - lms[8].y) ** 2 + ((z4 - z8) * 0.55) ** 2)
        return d_pinch / palm_3d

    def _parse_hands(self, hand_landmarks_list, w: int, h: int) -> list[HandState]:
        raw = []
        for lms in hand_landmarks_list:
            pts = [(lm.x * w, lm.y * h) for lm in lms]
            cx = (pts[0][0] + pts[5][0] + pts[9][0] + pts[17][0]) * 0.25
            cy = (pts[0][1] + pts[5][1] + pts[9][1] + pts[17][1]) * 0.25
            raw.append(((cx, cy), pts, lms))

        used: set[int] = set()
        assigned = []
        for center, pts, lms in raw:
            best_id = None
            best_d = max(w, h) * 0.30
            for pid, ph in self._prev_hands.items():
                if pid in used:
                    continue
                d = math.hypot(center[0] - ph.palm_center[0], center[1] - ph.palm_center[1])
                if d < best_d:
                    best_d = d
                    best_id = pid
            if best_id is not None:
                used.add(best_id)
                assigned.append((best_id, self._prev_hands[best_id], center, pts, lms))
            else:
                hid = self._next_id
                self._next_id += 1
                assigned.append((hid, None, center, pts, lms))

        out: list[HandState] = []
        new_prev: dict[int, HandState] = {}
        for hid, prev, _, pts, lms in assigned:
            if prev is not None:
                sm_pts = [
                    (prev.landmarks_px[i][0] * 0.28 + pts[i][0] * 0.72, prev.landmarks_px[i][1] * 0.28 + pts[i][1] * 0.72)
                    for i in range(21)
                ]
            else:
                sm_pts = pts

            palm_center = (
                (sm_pts[0][0] + sm_pts[5][0] + sm_pts[9][0] + sm_pts[17][0]) * 0.25,
                (sm_pts[0][1] + sm_pts[5][1] + sm_pts[9][1] + sm_pts[17][1]) * 0.25,
            )
            palm_size = max(24.0, math.hypot(sm_pts[0][0] - sm_pts[9][0], sm_pts[0][1] - sm_pts[9][1]))

            e_idx = self._finger_extended(sm_pts, 8, 6, 5)
            e_mid = self._finger_extended(sm_pts, 12, 10, 9)
            e_rng = self._finger_extended(sm_pts, 16, 14, 13)
            e_pnk = self._finger_extended(sm_pts, 20, 18, 17)

            raw_gap = self._pinch_gap_3d(lms)
            pinch_gap = (prev.pinch_gap * 0.30 + raw_gap * 0.70) if prev is not None else raw_gap
            pinch_pos = ((sm_pts[4][0] + sm_pts[8][0]) * 0.5, (sm_pts[4][1] + sm_pts[8][1]) * 0.5)

            is_open_palm = e_idx and e_mid and e_rng and e_pnk and pinch_gap > 0.38
            was_pinching = prev.pinching if prev is not None else False
            pinching = (pinch_gap < 0.50) if was_pinching else (pinch_gap < 0.24)
            if is_open_palm:
                pinching = False

            is_pointing = (not pinching) and e_idx and (not e_mid) and (not e_rng) and (not e_pnk)
            v_spread = math.hypot(sm_pts[8][0] - sm_pts[12][0], sm_pts[8][1] - sm_pts[12][1]) / palm_size
            is_peace = (not pinching) and e_idx and e_mid and (not e_rng) and (not e_pnk) and v_spread > 0.14
            peace_pos = ((sm_pts[8][0] + sm_pts[12][0]) * 0.5, (sm_pts[8][1] + sm_pts[12][1]) * 0.5)

            hs = HandState(
                hand_id=hid,
                landmarks_px=sm_pts,
                palm_center=palm_center,
                pinching=pinching,
                pinch_pos=pinch_pos,
                pinch_gap=pinch_gap,
                is_open_palm=is_open_palm,
                is_pointing=is_pointing,
                index_tip=sm_pts[8],
                is_peace=is_peace,
                peace_pos=peace_pos,
            )
            out.append(hs)
            new_prev[hid] = hs

        self._prev_hands = new_prev
        return out

    def toggle_explode(self) -> bool:
        self.target_explode = 0.0 if self.target_explode > 0.5 else 1.0
        return self.target_explode > 0.5

    def reset_view(self) -> None:
        self.yaw = 0.35
        self.pitch = 0.18
        self.roll = 0.0
        self.vel_yaw = 0.32
        self.vel_pitch = 0.0
        self.target_scale = 1.0
        self.target_explode = 0.0
        self.target_offset_x = 0.0
        self.target_offset_y = 0.0
        self.isolated_part = None

    def update(self, hand_landmarks_list, w: int, h: int, dt: float, now: float, fresh_hands: bool = True) -> StarkControlOutput:
        dt = min(max(dt, 1e-4), 0.05)
        if fresh_hands:
            hands = self._parse_hands(hand_landmarks_list, w, h)
        else:
            hands = list(self._prev_hands.values())

        out = StarkControlOutput(hands=hands)
        pinchers = [hd for hd in hands if hd.pinching]
        open_palms = [hd for hd in hands if hd.is_open_palm]
        actively_manipulated = False

        # 0. PALM PROJECTOR MODE: hologram levitates directly above a single open palm with volumetric beam!
        if self.palm_projector_mode and len(open_palms) == 1 and len(pinchers) < 2:
            palm = open_palms[0]
            px, py = palm.palm_center
            out.palm_beam_origin = (px, py)
            # Float hologram cleanly 155px above the open palm!
            self.target_offset_x = float(np.clip(px - w * 0.5, -w * 0.36, w * 0.36))
            self.target_offset_y = float(np.clip((py - 155.0) - h * 0.48, -h * 0.34, h * 0.24))
            self.target_scale = 0.72
            out.mode_label = "PALM PROJECTOR ACTIVE"
        elif self.palm_projector_mode and len(open_palms) == 0 and not self._zoom_active:
            out.mode_label = "PALM PROJECTOR: BUKA 1 TELAPAK"

        # 1. TWO-HAND PINCH -> Smooth 3D Zoom + Roll + Spatial Grab/Carry anywhere in room!
        if len(pinchers) >= 2:
            self._rot_hand_id = None
            self._explode_gesture_active = False
            self._zoom_lost_since = None
            actively_manipulated = True

            p0, p1 = pinchers[0].pinch_pos, pinchers[1].pinch_pos
            dist = max(45.0, math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)

            if not self._zoom_active:
                self._zoom_active = True
                self._zoom_base_dist = dist
                self._zoom_base_scale = self.target_scale
                self._zoom_base_angle = ang
                self._zoom_base_roll = self.roll
                self._zoom_base_mid = mid
                self._zoom_base_off = (self.target_offset_x, self.target_offset_y)
            else:
                ratio = dist / max(self._zoom_base_dist, 40.0)
                self.target_scale = float(np.clip(self._zoom_base_scale * ratio, 0.45, 2.30))
                d_ang = math.atan2(math.sin(ang - self._zoom_base_angle), math.cos(ang - self._zoom_base_angle))
                self.roll = self._zoom_base_roll + d_ang * 0.85
                # Spatial carry: translate hologram smoothly with midpoint of both pinched hands!
                dx_m = mid[0] - self._zoom_base_mid[0]
                dy_m = mid[1] - self._zoom_base_mid[1]
                self.target_offset_x = float(np.clip(self._zoom_base_off[0] + dx_m, -w * 0.36, w * 0.36))
                self.target_offset_y = float(np.clip(self._zoom_base_off[1] + dy_m, -h * 0.30, h * 0.30))
                self.vel_yaw *= 0.85
                self.vel_pitch *= 0.85

            out.mode_label = f"MOVE & ZOOM {self.scale:.2f}x | ROLL {math.degrees(self.roll):+.0f}d"
        else:
            if self._zoom_active:
                if self._zoom_lost_since is None:
                    self._zoom_lost_since = now
                if (now - self._zoom_lost_since) >= 0.14:
                    self._zoom_active = False
                    self._zoom_lost_since = None

        # 2. TWO-HAND OPEN PALMS SPREAD / COMPRESS -> Live Exploded View!
        if not self._zoom_active and len(open_palms) >= 2:
            self._rot_hand_id = None
            actively_manipulated = True
            p0, p1 = open_palms[0].palm_center, open_palms[1].palm_center
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if not self._explode_gesture_active:
                self._explode_gesture_active = True
                self._explode_base_dist = dist
                self._explode_base_val = self.target_explode
            else:
                delta_norm = (dist - self._explode_base_dist) / max(w * 0.30, 220.0)
                self.target_explode = float(np.clip(self._explode_base_val + delta_norm, 0.0, 1.0))

            if self.target_explode > 0.65 and not self._last_explode_state_high:
                self._last_explode_state_high = True
                out.explode_delta_event = "exploded"
            elif self.target_explode < 0.25 and self._last_explode_state_high:
                self._last_explode_state_high = False
                out.explode_delta_event = "assembled"

            out.mode_label = f"EXPLODED VIEW  {int(self.explode * 100)}%"
        else:
            self._explode_gesture_active = False

        # 3. ONE-HAND PINCH & DRAG -> 360° 3D Inertial Rotation!
        if not self._zoom_active and not self._explode_gesture_active and len(pinchers) == 1:
            hd = pinchers[0]
            actively_manipulated = True
            self._rot_lost_since = None
            if self._rot_hand_id != hd.hand_id:
                self._rot_hand_id = hd.hand_id
                self._rot_last_pos = hd.pinch_pos
                self.vel_yaw = 0.0
                self.vel_pitch = 0.0
            else:
                dx = hd.pinch_pos[0] - self._rot_last_pos[0]
                dy = hd.pinch_pos[1] - self._rot_last_pos[1]
                self._rot_last_pos = hd.pinch_pos
                sens = 4.4 / max(w, 640)
                d_yaw = dx * sens
                d_pitch = dy * sens
                self.yaw += d_yaw
                self.pitch = float(np.clip(self.pitch + d_pitch, -1.35, 1.35))
                if fresh_hands:
                    self.vel_yaw = self.vel_yaw * 0.45 + (d_yaw / max(dt, 0.012)) * 0.55
                    self.vel_pitch = self.vel_pitch * 0.45 + (d_pitch / max(dt, 0.012)) * 0.55
            out.mode_label = "ROTATING 3D HOLOGRAM"
        else:
            if self._rot_hand_id is not None:
                if self._rot_lost_since is None:
                    self._rot_lost_since = now
                if (now - self._rot_lost_since) >= 0.12:
                    self._rot_hand_id = None
                    self._rot_lost_since = None

        # 4. ONE-HAND POINTING INDEX -> J.A.R.V.I.S. Component Scan Pointer!
        if not actively_manipulated:
            pointers = [hd for hd in hands if hd.is_pointing]
            if len(pointers) == 1:
                out.pointer_pos = pointers[0].index_tip
                out.mode_label = "SCANNING COMPONENT (TEKAN I: ISOLATE)"

        # 5. ONE-HAND PEACE SIGN (hold 0.48s) -> Hands-free Switch Hologram Model!
        peace_hand = next((hd for hd in hands if hd.is_peace), None) if not actively_manipulated else None
        if peace_hand is not None and (now - self._last_peace_switch) >= 1.2:
            if self._peace_since is None:
                self._peace_since = now
            prog = float(np.clip((now - self._peace_since) / 0.48, 0.0, 1.0))
            out.peace_progress = prog
            out.peace_pos = peace_hand.peace_pos
            out.mode_label = f"SWITCHING MODEL {int(prog * 100)}%"
            if prog >= 1.0:
                out.switch_model_triggered = True
                self._last_peace_switch = now
                self._peace_since = None
                out.peace_progress = 0.0
        else:
            self._peace_since = None

        if self.isolated_part and out.mode_label == "HOLO-STANDBY":
            out.mode_label = f"ISOLATED: {self.isolated_part}"

        # 6. Apply smooth inertia, damping & spring interpolation
        if not actively_manipulated:
            self.yaw += self.vel_yaw * dt
            self.pitch = float(np.clip(self.pitch + self.vel_pitch * dt, -1.35, 1.35))
            self.vel_yaw = self.vel_yaw * math.exp(-2.2 * dt) + 0.28 * (1.0 - math.exp(-1.1 * dt))
            self.vel_pitch *= math.exp(-3.2 * dt)
            self.roll *= math.exp(-1.2 * dt)

        self.scale += (self.target_scale - self.scale) * min(1.0, 10.0 * dt)
        self.explode += (self.target_explode - self.explode) * min(1.0, 8.5 * dt)
        self.offset_x += (self.target_offset_x - self.offset_x) * min(1.0, 11.0 * dt)
        self.offset_y += (self.target_offset_y - self.offset_y) * min(1.0, 11.0 * dt)

        out.angular_speed = math.hypot(self.vel_yaw, self.vel_pitch)
        return out
