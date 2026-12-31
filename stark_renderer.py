import math
from dataclasses import dataclass

import cv2
import numpy as np

from hologram_models import HoloAssembly, HoloPart
from stark_audio import StarkAudioEngine
from stark_gestures import HandState, StarkControlOutput, StarkGestureController

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass(frozen=True)
class HoloTheme:
    name: str
    primary: tuple[int, int, int]    # BGR
    accent: tuple[int, int, int]
    core: tuple[int, int, int]
    ring: tuple[int, int, int]
    highlight: tuple[int, int, int]


THEMES: tuple[HoloTheme, ...] = (
    HoloTheme(
        name="STARK CYAN",
        primary=(255, 215, 75),    # iconic J.A.R.V.I.S. ice cyan
        accent=(85, 195, 255),     # warm Stark amber-gold
        core=(255, 248, 205),      # white-hot plasma cyan
        ring=(215, 155, 55),       # deep holo blue
        highlight=(75, 215, 255),  # target-lock gold
    ),
    HoloTheme(
        name="MARK 85 GOLD",
        primary=(85, 195, 255),    # gold
        accent=(75, 95, 255),      # iron-man crimson
        core=(195, 242, 255),      # bright solar core
        ring=(70, 145, 210),       # bronze ring
        highlight=(255, 235, 110), # cyan target lock
    ),
    HoloTheme(
        name="TESSERACT",
        primary=(255, 155, 115),   # electric sapphire
        accent=(255, 125, 225),    # quantum magenta
        core=(255, 245, 220),      # crystal core
        ring=(210, 110, 140),      # cosmic violet
        highlight=(120, 245, 255), # gold lock
    ),
)


def _scale_col(bgr: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    return (
        min(255, max(0, int(bgr[0] * f))),
        min(255, max(0, int(bgr[1] * f))),
        min(255, max(0, int(bgr[2] * f))),
    )


def _rot_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (rz @ rx @ ry).astype(np.float32)


def _axis_rot(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def _project_4d(verts_4d: np.ndarray, t: float, explode: float) -> np.ndarray:
    a1 = t * 0.75
    a2 = t * 0.48
    c1, s1 = math.cos(a1), math.sin(a1)
    c2, s2 = math.cos(a2), math.sin(a2)

    v = verts_4d.copy()
    x, w = v[:, 0].copy(), v[:, 3].copy()
    v[:, 0] = x * c1 - w * s1
    v[:, 3] = x * s1 + w * c1
    z, w = v[:, 2].copy(), v[:, 3].copy()
    v[:, 2] = z * c2 - w * s2
    v[:, 3] = z * s2 + w * c2

    dist_4d = 2.05 - 0.35 * explode
    factor = (1.35 + 0.35 * explode) / np.maximum(0.45, dist_4d - v[:, 3])
    return (v[:, :3] * factor[:, None]).astype(np.float32)


class StarkRenderer:
    """
    Movie-grade J.A.R.V.I.S. 3D Volumetric Hologram Renderer v2:
    - Translucent 3D holographic glass panels with directional Fresnel shading & animated scanlines
    - 56 swirling 3D orbital energy motes that pulse outward on Explode / Model Switch
    - Volumetric Palm Projector light cone shooting upward from open hand into the floating 3D object
    - Component Isolation focus (ghosts non-selected parts while spotlighting isolated sub-assembly)
    - Fast 1/2-res additive Gaussian bloom maintaining 70-100+ FPS at full 1280x720 HD
    """

    def __init__(self):
        self.theme_idx = 0
        self.volumetric_fill = True
        self.time_s = 0.0
        self.transition_t = 1.0
        self.burst_pulse = 0.0           # radial particle expansion burst on explode/switch
        self.locked_part_name: str | None = None
        self._last_locked_name: str | None = None

        # Pre-generate 56 3D orbital holographic data motes (spherical orbit params)
        rng = np.random.default_rng(2026)
        self._mote_r = rng.uniform(0.95, 1.62, 56).astype(np.float32)
        self._mote_theta = rng.uniform(0.0, math.tau, 56).astype(np.float32)
        self._mote_phi = rng.uniform(-0.95, 0.95, 56).astype(np.float32)
        self._mote_spd = rng.uniform(0.35, 1.15, 56).astype(np.float32) * rng.choice([-1.0, 1.0], 56).astype(np.float32)

        self._telemetry_log: list[str] = [
            "> J.A.R.V.I.S. HOLOLAB v4.0 ONLINE",
            "> 1-PINCH: ROTATE | 2-PINCH: MOVE/ZOOM",
            "> 2 OPEN PALMS -> EXPLODED VIEW",
            "> [P] PALM BEAM | [I] ISOLATE PART",
            "> INDEX POINT  -> TARGET LOCK SCAN",
        ]

    @property
    def theme(self) -> HoloTheme:
        return THEMES[self.theme_idx]

    def cycle_theme(self) -> str:
        self.theme_idx = (self.theme_idx + 1) % len(THEMES)
        self.log(f"> HUD THEME -> {self.theme.name}")
        return self.theme.name

    def trigger_materialize(self, model_title: str) -> None:
        self.transition_t = 0.0
        self.burst_pulse = 1.0
        self.locked_part_name = None
        self.log(f"> LOADED MODEL: {model_title}")

    def trigger_burst(self) -> None:
        self.burst_pulse = 1.0

    def log(self, msg: str) -> None:
        self._telemetry_log.append(msg)
        if len(self._telemetry_log) > 9:
            self._telemetry_log = self._telemetry_log[-9:]

    def _role_color(self, role: str) -> tuple[int, int, int]:
        th = self.theme
        if role == "accent":
            return th.accent
        if role == "core":
            return th.core
        if role == "ring":
            return th.ring
        return th.primary

    def render(
        self,
        frame: np.ndarray,
        assembly: HoloAssembly,
        ctrl: StarkGestureController,
        ctrl_out: StarkControlOutput,
        audio: StarkAudioEngine,
        dt: float,
        fps: float,
        frame_ms: float,
        show_hands: bool = True,
        show_hud: bool = True,
    ) -> np.ndarray:
        self.time_s += dt
        if self.transition_t < 1.0:
            self.transition_t = min(1.0, self.transition_t + dt * 2.2)
        if self.burst_pulse > 0.005:
            self.burst_pulse *= math.exp(-4.2 * dt)
        else:
            self.burst_pulse = 0.0

        out = frame.copy()
        h, w = out.shape[:2]
        cx, cy = w * 0.5 + ctrl.offset_x, h * 0.48 + ctrl.offset_y

        mat_ease = 1.0 - (1.0 - self.transition_t) ** 3
        focal = min(w, h) * 0.92 * ctrl.scale * (0.65 + 0.35 * mat_ease)
        cam_z = 4.65
        rot_global = _rot_matrix(ctrl.yaw, ctrl.pitch, ctrl.roll)

        # 1. Transform & project all 3D sub-components
        projected_parts: list[tuple[HoloPart, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], float]] = []
        for part in assembly.parts:
            if part.is_4d and part.verts_4d is not None:
                v_local = _project_4d(part.verts_4d, self.time_s, ctrl.explode)
            else:
                v_local = part.vertices.copy()
                if part.spin_axis and abs(part.spin_speed) > 1e-4:
                    v_local = v_local @ _axis_rot(part.spin_axis, self.time_s * part.spin_speed).T

            if ctrl.explode > 0.002:
                v_local = v_local + part.explode_vec[None, :] * ctrl.explode

            v_world = v_local @ rot_global.T
            z_cam = np.maximum(0.65, cam_z - v_world[:, 2])
            px = cx + (v_world[:, 0] / z_cam) * focal
            py = cy + (v_world[:, 1] / z_cam) * focal
            pts_2d = np.stack([px, py], axis=1).astype(np.float32)

            cent_2d = (float(np.mean(px)), float(np.mean(py)))
            mean_z = float(np.mean(v_world[:, 2]))
            projected_parts.append((part, pts_2d, v_world, v_world[:, 2], cent_2d, mean_z))

        projected_parts.sort(key=lambda item: item[5])

        # 2. Check Index-Finger Target Lock
        locked_part: tuple[HoloPart, tuple[float, float]] | None = None
        if ctrl_out.pointer_pos is not None:
            px_i, py_i = ctrl_out.pointer_pos
            best_d = 128.0
            for part, _, _, _, cent_2d, _ in projected_parts:
                d = math.hypot(px_i - cent_2d[0], py_i - cent_2d[1])
                if d < best_d:
                    best_d = d
                    locked_part = (part, cent_2d)

        new_lock_name = locked_part[0].name if locked_part is not None else None
        if new_lock_name is not None and new_lock_name != self._last_locked_name:
            audio.play("lock", pan=locked_part[1][0] / max(w, 1), gain=0.78)
            self.log(f"> LOCK: {new_lock_name}")
        self._last_locked_name = new_lock_name
        self.locked_part_name = new_lock_name

        # 3. Build fast 1/2-res Volumetric Glass Fill + Bloom Layers!
        gw, gh = max(64, w // 2), max(36, h // 2)
        glow = np.zeros((gh, gw, 3), dtype=np.uint8)
        holo_fill = np.zeros((gh, gw, 3), dtype=np.uint8)

        # Volumetric Palm Projector Light Cone shooting upward from open palm!
        if ctrl_out.palm_beam_origin is not None:
            self._draw_palm_beam(holo_fill, glow, ctrl_out.palm_beam_origin, (cx, cy), ctrl.scale, is_half=True)

        # Ambient holotable rings on glow layer
        self._draw_holo_stage_rings(glow, cx * 0.5, cy * 0.5, min(gw, gh) * 0.34 * ctrl.scale, mat_ease, is_glow=True)

        # 56 Swirling 3D Orbital Energy Motes!
        self._draw_orbital_motes(glow, cx, cy, focal, cam_z, rot_global, ctrl.explode, mat_ease)

        scan_y_limit = int(h * (0.10 + 0.90 * self.transition_t)) if self.transition_t < 0.99 else h
        crisp_edges: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int, int], int]] = []
        iso_target = ctrl.isolated_part

        for part, pts_2d, v_world, zs, cent_2d, _ in projected_parts:
            is_locked = (new_lock_name == part.name)
            is_isolated = (iso_target is not None and iso_target == part.name)
            is_ghosted = (iso_target is not None and iso_target != part.name)

            base_col = self.theme.highlight if (is_locked or is_isolated) else self._role_color(part.role)
            vis_mult = 0.20 if is_ghosted else 1.0

            # A. Translucent Volumetric 3D Glass Faces (Fresnel / directional shading!)
            if self.volumetric_fill and part.faces and not is_ghosted:
                for poly in part.faces:
                    p_ys = [pts_2d[i, 1] for i in poly]
                    if self.transition_t < 0.99 and min(p_ys) > scan_y_limit:
                        continue
                    # Compute 3D face normal Z component for crisp Fresnel / directional sheen!
                    v0, v1, v2 = v_world[poly[0]], v_world[poly[1]], v_world[poly[2]]
                    nrm = np.cross(v1 - v0, v2 - v0)
                    n_len = float(np.linalg.norm(nrm)) + 1e-6
                    facing = abs(float(nrm[2]) / n_len)
                    # Fresnel holographic glass: brighter at grazing angles & bright for core/locked!
                    fresnel = (0.28 + 0.45 * (1.0 - facing)) if part.role != "core" else 0.72
                    if is_locked or is_isolated:
                        fresnel = min(1.0, fresnel + 0.32)
                    fill_col = _scale_col(base_col, fresnel * 0.36 * mat_ease)
                    poly_half = np.array([(int(pts_2d[i, 0] * 0.5), int(pts_2d[i, 1] * 0.5)) for i in poly], dtype=np.int32)
                    cv2.fillPoly(holo_fill, [poly_half], fill_col, lineType=cv2.LINE_AA)

            # B. Depth-cued Wireframe Edges
            for a, b in part.edges:
                x1, y1 = float(pts_2d[a, 0]), float(pts_2d[a, 1])
                x2, y2 = float(pts_2d[b, 0]), float(pts_2d[b, 1])
                if self.transition_t < 0.99 and min(y1, y2) > scan_y_limit:
                    continue
                z_avg = (float(zs[a]) + float(zs[b])) * 0.5
                depth_k = float(np.clip(0.72 + z_avg * 0.24, 0.38, 1.0)) * vis_mult
                if is_locked or is_isolated:
                    depth_k = min(1.0, depth_k + 0.30)

                if is_ghosted:
                    # Ghosted non-isolated parts render additively as faint translucent cyan blueprints (never dark lines!)
                    ghost_c = _scale_col(base_col, 0.26 * mat_ease)
                    cv2.line(holo_fill, (int(x1 * 0.5), int(y1 * 0.5)), (int(x2 * 0.5), int(y2 * 0.5)), ghost_c, 1, cv2.LINE_AA)
                else:
                    col = _scale_col(base_col, depth_k * mat_ease)
                    g_col = _scale_col(base_col, depth_k * (0.85 if (is_locked or is_isolated) else 0.56) * mat_ease)
                    thick = 2 if (is_locked or is_isolated or part.role == "core") else 1

                    cv2.line(
                        glow,
                        (int(x1 * 0.5), int(y1 * 0.5)),
                        (int(x2 * 0.5), int(y2 * 0.5)),
                        g_col,
                        2 if (is_locked or is_isolated) else 1,
                        cv2.LINE_AA,
                    )
                    crisp_edges.append(((int(x1), int(y1)), (int(x2), int(y2)), col, thick))

            if (is_locked or is_isolated or part.role == "core") and not is_ghosted:
                for vx, vy in pts_2d[::2]:
                    if vy <= scan_y_limit:
                        cv2.circle(glow, (int(vx * 0.5), int(vy * 0.5)), 2, base_col, -1, cv2.LINE_AA)

        # Animated subtle horizontal holographic scanline banding on translucent glass layer!
        if self.volumetric_fill:
            scan_offset = int(self.time_s * 26.0) % 3
            holo_fill[scan_offset::3, :] = (holo_fill[scan_offset::3, :].astype(np.uint16) * 165 >> 8).astype(np.uint8)
            fill_up = cv2.resize(holo_fill, (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(out, 1.0, fill_up, 0.88, 0.0, dst=out)

        # Materialize laser scanline sweep
        if self.transition_t < 0.98:
            sy_half = max(1, min(gh - 2, scan_y_limit // 2))
            cv2.line(glow, (int(cx * 0.5 - 165), sy_half), (int(cx * 0.5 + 165), sy_half), self.theme.core, 3, cv2.LINE_AA)

        # Single fast Gaussian bloom pass composited onto full-res frame
        glow_blur = cv2.GaussianBlur(glow, (0, 0), sigmaX=5.0, sigmaY=5.0)
        glow_up = cv2.resize(glow_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(out, 1.0, glow_up, 0.78, 0.0, dst=out)

        # 4. Crisp 3D hologram wireframe + stage rings + palm emitter ring
        self._draw_holo_stage_rings(out, cx, cy, min(w, h) * 0.34 * ctrl.scale, mat_ease, is_glow=False)

        if ctrl_out.palm_beam_origin is not None:
            px_b, py_b = int(ctrl_out.palm_beam_origin[0]), int(ctrl_out.palm_beam_origin[1])
            cv2.ellipse(out, (px_b, py_b), (26, 9), 0, 0, 360, self.theme.core, 2, cv2.LINE_AA)
            cv2.ellipse(out, (px_b, py_b), (14, 5), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)

        for p1, p2, col, thick in crisp_edges:
            cv2.line(out, p1, p2, col, thick, cv2.LINE_AA)

        if self.transition_t < 0.98:
            cv2.line(out, (int(cx - 330), scan_y_limit), (int(cx + 330), scan_y_limit), (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Component Callouts (Target Lock OR Isolated Part OR Exploded Schematic!)
        iso_match = next(((p, c2) for p, _, _, _, c2, _ in projected_parts if p.name == iso_target), None) if iso_target else None
        if locked_part is not None:
            self._draw_target_lock(out, locked_part[0], locked_part[1], ctrl_out.pointer_pos, prefix="TARGET")
        elif iso_match is not None:
            self._draw_target_lock(out, iso_match[0], iso_match[1], None, prefix="ISOLATED")
        elif ctrl.explode > 0.32:
            used_left_y: list[int] = []
            used_right_y: list[int] = []
            for part, _, _, _, cent_2d, _ in projected_parts:
                if np.linalg.norm(part.explode_vec) < 0.15:
                    continue
                side = 1 if cent_2d[0] >= cx else -1
                used = used_right_y if side > 0 else used_left_y
                ex = int(cent_2d[0] + side * 56)
                ey = int(cent_2d[1])
                while any(abs(ey - uy) < 22 for uy in used):
                    ey += 22 if ey < h * 0.65 else -22
                ey = max(92, min(h - 76, ey))
                used.append(ey)
                col = self._role_color(part.role)
                cv2.circle(out, (int(cent_2d[0]), int(cent_2d[1])), 3, col, -1, cv2.LINE_AA)
                cv2.line(out, (int(cent_2d[0]), int(cent_2d[1])), (ex, ey), _scale_col(col, 0.78), 1, cv2.LINE_AA)
                tx = ex + 6 if side > 0 else max(12, ex - 6 - len(part.name) * 6)
                cv2.putText(out, part.name, (tx + 1, ey + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (10, 14, 20), 2, cv2.LINE_AA)
                cv2.putText(out, part.name, (tx, ey + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

        # 6. Futuristic Stark Hand Reticles
        if show_hands:
            self._draw_stark_hands(out, ctrl_out.hands, ctrl_out)

        # 7. J.A.R.V.I.S. HUD Overlay + Corner Viewfinder Brackets
        if show_hud:
            self._draw_corner_brackets(out)
            self._draw_hud(out, assembly, ctrl, ctrl_out, audio, fps, frame_ms)

        return out

    def _draw_orbital_motes(
        self,
        glow: np.ndarray,
        cx: float,
        cy: float,
        focal: float,
        cam_z: float,
        rot_global: np.ndarray,
        explode: float,
        mat_ease: float,
    ) -> None:
        gh, gw = glow.shape[:2]
        ang = self._mote_theta + self.time_s * self._mote_spd
        r = self._mote_r * (1.0 + 0.35 * explode + 0.45 * self.burst_pulse)
        cp = np.cos(self._mote_phi)
        pts = np.stack([r * cp * np.cos(ang), r * np.sin(self._mote_phi), r * cp * np.sin(ang)], axis=1).astype(np.float32)
        pw = pts @ rot_global.T
        zc = np.maximum(0.8, cam_z - pw[:, 2])
        xs = ((cx + (pw[:, 0] / zc) * focal) * 0.5).astype(np.int32)
        ys = ((cy + (pw[:, 1] / zc) * focal) * 0.5).astype(np.int32)
        col_p = _scale_col(self.theme.core, 0.80 * mat_ease)
        col_a = _scale_col(self.theme.accent, 0.72 * mat_ease)
        for i in range(len(xs)):
            x, y = int(xs[i]), int(ys[i])
            if 2 <= x < gw - 2 and 2 <= y < gh - 2:
                cv2.circle(glow, (x, y), 2 if (i % 5 == 0) else 1, col_a if (i % 3 == 0) else col_p, -1, cv2.LINE_AA)

    def _draw_palm_beam(
        self,
        holo_fill: np.ndarray,
        glow: np.ndarray,
        origin: tuple[float, float],
        target: tuple[float, float],
        scale: float,
        is_half: bool = True,
    ) -> None:
        k = 0.5 if is_half else 1.0
        ox, oy = int(origin[0] * k), int(origin[1] * k)
        tx, ty = int(target[0] * k), int(target[1] * k)
        spread = int(115 * scale * k)
        cone = np.array([[ox - 6, oy], [ox + 6, oy], [tx + spread, ty + 14], [tx - spread, ty + 14]], dtype=np.int32)
        cv2.fillPoly(holo_fill, [cone], _scale_col(self.theme.primary, 0.24), lineType=cv2.LINE_AA)
        cv2.line(glow, (ox, oy), (tx - spread, ty + 14), _scale_col(self.theme.primary, 0.55), 1, cv2.LINE_AA)
        cv2.line(glow, (ox, oy), (tx + spread, ty + 14), _scale_col(self.theme.primary, 0.55), 1, cv2.LINE_AA)
        cv2.circle(glow, (ox, oy), 10, self.theme.core, -1, cv2.LINE_AA)

    def _draw_holo_stage_rings(self, canvas: np.ndarray, cx: float, cy: float, r_base: float, ease: float, is_glow: bool) -> None:
        r = max(24, int(r_base * ease))
        col_dim = _scale_col(self.theme.ring, 0.42 if is_glow else 0.55)
        col_acc = _scale_col(self.theme.accent, 0.48 if is_glow else 0.65)
        icx, icy = int(cx), int(cy)

        a1 = int((self.time_s * 24.0) % 360)
        a2 = int((-self.time_s * 18.0) % 360)
        for off in (0, 120, 240):
            cv2.ellipse(canvas, (icx, icy), (r, r), 0, a1 + off, a1 + off + 68, col_dim, 1, cv2.LINE_AA)
        r_out = int(r * 1.12)
        for off in (30, 210):
            cv2.ellipse(canvas, (icx, icy), (r_out, r_out), 0, a2 + off, a2 + off + 85, col_acc, 1, cv2.LINE_AA)

        ey = int(cy + r * 0.92)
        if ey < canvas.shape[0] - 8:
            cv2.ellipse(canvas, (icx, ey), (int(r * 0.78), max(6, int(r * 0.14))), 0, 0, 360, col_dim, 1, cv2.LINE_AA)

    def _draw_corner_brackets(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        c = _scale_col(self.theme.primary, 0.55)
        m, L = 8, 18
        # Top-right sleek J.A.R.V.I.S. viewfinder bracket
        cv2.line(frame, (w - m - L, m), (w - m, m), c, 1, cv2.LINE_AA)
        cv2.line(frame, (w - m, m), (w - m, m + L), c, 1, cv2.LINE_AA)

    def _draw_target_lock(
        self,
        frame: np.ndarray,
        part: HoloPart,
        cent: tuple[float, float],
        pointer: tuple[float, float] | None,
        prefix: str = "TARGET",
    ) -> None:
        h, w = frame.shape[:2]
        tx, ty = int(cent[0]), int(cent[1])
        col = self.theme.highlight

        ang = int((self.time_s * 95.0) % 360)
        for off in (0, 90, 180, 270):
            cv2.ellipse(frame, (tx, ty), (26, 26), 0, ang + off, ang + off + 48, col, 2, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 4, (255, 255, 255), -1, cv2.LINE_AA)

        if pointer is not None:
            cv2.line(frame, (int(pointer[0]), int(pointer[1])), (tx, ty), _scale_col(col, 0.55), 1, cv2.LINE_AA)

        bw, bh = 304, 52
        side = 1 if tx < w * 0.56 else -1
        bx = max(14, min(w - bw - 14, tx + side * 62 if side > 0 else tx - 62 - bw))
        by = max(90, min(h - bh - 70, ty - 48))

        elbow_x = bx if side > 0 else bx + bw
        cv2.line(frame, (tx + side * 22, ty - 14), (elbow_x, by + 18), col, 1, cv2.LINE_AA)

        roi = frame[by : by + bh, bx : bx + bw]
        cv2.addWeighted(np.full_like(roi, (14, 18, 24)), 0.82, roi, 0.18, 0, dst=roi)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), col, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{prefix}: {part.name}", (bx + 8, by + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, part.specs[:42], (bx + 8, by + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)

    def _draw_stark_hands(self, frame: np.ndarray, hands: list[HandState], ctrl_out: StarkControlOutput) -> None:
        th = self.theme
        for hd in hands:
            pts = [(int(p[0]), int(p[1])) for p in hd.landmarks_px]
            bone_col = th.highlight if hd.pinching else _scale_col(th.primary, 0.62)
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], bone_col, 1, cv2.LINE_AA)
            for i in (0, 4, 8, 12, 16, 20):
                cv2.circle(frame, pts[i], 3, th.core if i in (4, 8) else th.primary, -1, cv2.LINE_AA)

            if hd.pinching:
                px, py = int(hd.pinch_pos[0]), int(hd.pinch_pos[1])
                cv2.circle(frame, (px, py), 14, th.highlight, 2, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
            elif hd.is_open_palm:
                px, py = int(hd.palm_center[0]), int(hd.palm_center[1])
                cv2.circle(frame, (px, py), 18, th.accent, 1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 6, th.primary, 1, cv2.LINE_AA)
            elif hd.is_pointing:
                ix, iy = int(hd.index_tip[0]), int(hd.index_tip[1])
                cv2.circle(frame, (ix, iy), 11, th.highlight, 1, cv2.LINE_AA)
                cv2.circle(frame, (ix, iy), 3, (255, 255, 255), -1, cv2.LINE_AA)

        if ctrl_out.peace_pos is not None and ctrl_out.peace_progress > 0.02:
            pcx, pcy = int(ctrl_out.peace_pos[0]), int(ctrl_out.peace_pos[1])
            cv2.ellipse(frame, (pcx, pcy), (24, 24), -90, 0, int(360 * ctrl_out.peace_progress), th.highlight, 3, cv2.LINE_AA)

    def _draw_hud(
        self,
        frame: np.ndarray,
        assembly: HoloAssembly,
        ctrl: StarkGestureController,
        ctrl_out: StarkControlOutput,
        audio: StarkAudioEngine,
        fps: float,
        frame_ms: float,
    ) -> None:
        h, w = frame.shape[:2]
        th = self.theme

        # 1. Top-Left Stark Industries Header + Live Mode Pill
        hx0, hy0, hx1, hy1 = 14, 14, 368, 82
        roi = frame[hy0:hy1, hx0:hx1]
        cv2.addWeighted(np.full_like(roi, (12, 16, 22)), 0.74, roi, 0.26, 0, dst=roi)
        cv2.rectangle(frame, (hx0, hy0), (hx1, hy1), _scale_col(th.primary, 0.70), 1, cv2.LINE_AA)

        cv2.putText(frame, f"STARK LAB // {assembly.code} {assembly.title}", (hx0 + 10, hy0 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 248, 252), 1, cv2.LINE_AA)
        cv2.putText(frame, assembly.subtitle, (hx0 + 10, hy0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.31, th.primary, 1, cv2.LINE_AA)
        cv2.line(frame, (hx0 + 8, hy0 + 46), (hx1 - 8, hy0 + 46), (48, 60, 74), 1)
        dot_c = th.highlight if ctrl_out.mode_label != "HOLO-STANDBY" else (120, 235, 175)
        cv2.circle(frame, (hx0 + 14, hy0 + 62), 4, dot_c, -1, cv2.LINE_AA)
        cv2.putText(frame, ctrl_out.mode_label[:42], (hx0 + 24, hy0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 242, 250), 1, cv2.LINE_AA)

        # 2. Bottom-Right J.A.R.V.I.S. Telemetry Console
        tw, th_box = 352, 224
        x0, y0, x1, y1 = w - tw - 14, h - th_box - 14, w - 14, h - 14
        if x0 > 0 and y0 > 0:
            roi_t = frame[y0:y1, x0:x1]
            cv2.addWeighted(np.full_like(roi_t, (12, 16, 22)), 0.78, roi_t, 0.22, 0, dst=roi_t)
            cv2.rectangle(frame, (x0, y0), (x1, y1), _scale_col(th.primary, 0.65), 1, cv2.LINE_AA)

            cv2.putText(frame, "J.A.R.V.I.S. // 3D TELEMETRY", (x0 + 10, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, th.primary, 1, cv2.LINE_AA)
            cv2.putText(frame, f"{fps:2.0f} fps  {frame_ms:2.0f} ms", (x1 - 96, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 235, 195), 1, cv2.LINE_AA)
            cv2.line(frame, (x0 + 8, y0 + 27), (x1 - 8, y0 + 27), (48, 60, 74), 1)

            vol_tag = "GLASS" if self.volumetric_fill else "WIRE"
            cv2.putText(
                frame,
                f"parts {len(assembly.parts)}  verts {assembly.vertex_count}  faces {assembly.face_count}  [{vol_tag}]",
                (x0 + 10, y0 + 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (232, 238, 246),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"scale {ctrl.scale:.2f}x  explode {int(ctrl.explode * 100):3d}%  yaw {math.degrees(ctrl.yaw) % 360:3.0f}d",
                (x0 + 10, y0 + 61),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                th.accent,
                1,
                cv2.LINE_AA,
            )

            bx0, by0, bx1, by1 = x0 + 10, y0 + 70, x1 - 10, y0 + 80
            cv2.rectangle(frame, (bx0, by0), (bx1, by1), (42, 54, 68), 1)
            fill_x = bx0 + int((bx1 - bx0) * ctrl.explode)
            if fill_x > bx0:
                cv2.rectangle(frame, (bx0 + 1, by0 + 1), (fill_x, by1 - 1), th.accent, -1)

            wx0, wy0, wx1, wy1 = x0 + 10, y0 + 86, x1 - 10, y0 + 114
            cv2.rectangle(frame, (wx0, wy0), (wx1, wy1), (36, 46, 58), 1)
            wave = audio.get_waveform(80)
            mid_y = (wy0 + wy1) // 2
            if len(wave) >= 2:
                xs = np.linspace(wx0 + 2, wx1 - 2, len(wave))
                ys = np.clip(mid_y - wave * 20.0, wy0 + 2, wy1 - 2)
                w_pts = np.stack([xs, ys], axis=1).astype(np.int32)
                cv2.polylines(frame, [w_pts], False, th.primary, 1, cv2.LINE_AA)

            ly = y0 + 131
            for entry in self._telemetry_log[-6:]:
                c = th.highlight if ("LOCK" in entry or "ISOLATE" in entry) else (th.primary if ("MODEL" in entry or "PALM" in entry) else (175, 188, 202))
                cv2.putText(frame, entry[:44], (x0 + 10, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.33, c, 1, cv2.LINE_AA)
                ly += 15

        # 3. Bottom-Left Controls Strip
        bw = min(w - 392, 760)
        if bw >= 260:
            cx0, cy0, cx1, cy1 = 14, h - 54, 14 + bw, h - 14
            roi_c = frame[cy0:cy1, cx0:cx1]
            cv2.addWeighted(np.full_like(roi_c, (12, 16, 22)), 0.68, roi_c, 0.32, 0, dst=roi_c)
            cv2.rectangle(frame, (cx0, cy0), (cx1, cy1), (55, 70, 86), 1, cv2.LINE_AA)

            l1 = "1-Pinch:Putar | 2-Pinch:Geser/Zoom/Roll | 2-Telapak:Explode | Telunjuk:Scan | Peace:Model"
            palm_t = "PALM:ON" if ctrl.palm_projector_mode else "PALM:OFF"
            l2 = f"M:Model(5) | P:{palm_t} | I:Isolate | E:Explode | V:Glass/Wire | C:Theme | R:Reset | A:Hum | S:Mute | H:HUD | Q:Quit"
            cv2.putText(frame, l1, (cx0 + 10, cy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (232, 238, 246), 1, cv2.LINE_AA)
            cv2.putText(frame, l2, (cx0 + 10, cy0 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (162, 178, 196), 1, cv2.LINE_AA)
