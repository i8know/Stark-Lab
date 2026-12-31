import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class HoloPart:
    """Single independently-explodable, inspectable 3D sub-component with wireframe edges + optional translucent faces."""

    name: str
    specs: str
    vertices: np.ndarray                 # (N, 3) float32 local coordinates
    edges: np.ndarray                    # (E, 2) int32 vertex index pairs
    explode_vec: np.ndarray              # (3,) float32 displacement vector at explode=1.0
    faces: list[tuple[int, ...]] = field(default_factory=list)  # optional 3/4-gon translucent panels
    role: str = "primary"                # "primary" | "accent" | "core" | "ring"
    spin_axis: str = ""                  # "", "x", "y", "z"
    spin_speed: float = 0.0              # rad/s autonomous internal rotation
    is_4d: bool = False                  # Special 4D stereographic tesseract projection
    verts_4d: np.ndarray | None = None


@dataclass
class HoloAssembly:
    code: str
    title: str
    subtitle: str
    parts: list[HoloPart] = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return sum(len(p.vertices) for p in self.parts)

    @property
    def edge_count(self) -> int:
        return sum(len(p.edges) for p in self.parts)

    @property
    def face_count(self) -> int:
        return sum(len(p.faces) for p in self.parts)


def _ring(radius: float, n: int, z: float = 0.0, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, math.tau, n, endpoint=False) + phase
    verts = np.stack([np.cos(angles) * radius, np.sin(angles) * radius, np.full(n, z)], axis=1).astype(np.float32)
    edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int32)
    return verts, edges


def _cylinder(r_front: float, r_back: float, z_front: float, z_back: float, n: int, phase: float = 0.0):
    v1, e1 = _ring(r_front, n, z_front, phase)
    v2, e2 = _ring(r_back, n, z_back, phase)
    verts = np.vstack([v1, v2])
    edges = np.vstack([e1, e2 + n, np.array([[i, i + n] for i in range(n)], dtype=np.int32)])
    faces = [(i, (i + 1) % n, ((i + 1) % n) + n, i + n) for i in range(n)]
    return verts, edges, faces


def _icosahedron(radius: float = 1.0):
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float32,
    )
    raw /= np.linalg.norm(raw[0])
    verts = raw * radius
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    edge_set = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_set.add((min(u, v), max(u, v)))
    edges = np.array(sorted(edge_set), dtype=np.int32)
    return verts, edges, faces


def _merge_meshes(meshes: list[tuple]) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    all_v = []
    all_e = []
    all_f: list[tuple[int, ...]] = []
    offset = 0
    for item in meshes:
        v, e = item[0], item[1]
        f = item[2] if len(item) > 2 else []
        all_v.append(v)
        all_e.append(e + offset)
        for poly in f:
            all_f.append(tuple(idx + offset for idx in poly))
        offset += len(v)
    return np.vstack(all_v).astype(np.float32), np.vstack(all_e).astype(np.int32), all_f


def build_arc_reactor() -> HoloAssembly:
    """Mark LXXXV Arc Reactor — volumetric faceted core, translucent aperture & 10 toroidal coils."""
    parts: list[HoloPart] = []

    # 1. Central New-Element Faceted Core
    v_ico, e_ico, f_ico = _icosahedron(0.34)
    v_inner, e_inner = _ring(0.24, 12, 0.16)
    v_core, e_core, f_core = _merge_meshes([(v_ico, e_ico, f_ico), (v_inner, e_inner, [])])
    parts.append(
        HoloPart(
            name="VIBRANIUM-SYNTH CORE",
            specs="OUTPUT: 3.4 GJ/s | TEMP: 382 K | STABLE",
            vertices=v_core,
            edges=e_core,
            faces=f_core,
            explode_vec=np.array([0.0, 0.0, 1.05], dtype=np.float32),
            role="core",
            spin_axis="z",
            spin_speed=1.35,
        )
    )

    # 2. Iconic Mark VI / 85 Triangular Energy Aperture with translucent glass baffles
    tri_meshes = [(_ring(r, 3, z, phase=-math.pi / 2.0)) for r, z in ((0.58, 0.25), (0.42, 0.21), (0.54, 0.07))]
    v_tri, e_tri, _ = _merge_meshes(tri_meshes)
    tri_struts = np.array([[0, 3], [1, 4], [2, 5], [0, 6], [1, 7], [2, 8]], dtype=np.int32)
    e_tri = np.vstack([e_tri, tri_struts])
    f_tri = [
        (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5),
        (0, 1, 7, 6), (1, 2, 8, 7), (2, 0, 6, 8),
    ]
    parts.append(
        HoloPart(
            name="TRIANGULAR APERTURE",
            specs="FLUX GATE: 98.4% | HARMONIC LOCK",
            vertices=v_tri,
            edges=e_tri,
            faces=f_tri,
            explode_vec=np.array([0.0, 0.0, 0.65], dtype=np.float32),
            role="accent",
        )
    )

    # 3. 10 Copper/Magnetic Toroidal Field Coils (translucent 3D boxes in two 5-coil banks)
    for bank_idx, (start_i, label, exp_y) in enumerate(((0, "TOROIDAL COIL BANK-A", -0.58), (5, "TOROIDAL COIL BANK-B", 0.58))):
        coil_meshes = []
        for k in range(start_i, start_i + 5):
            ang = (k / 10.0) * math.tau
            ca, sa = math.cos(ang), math.sin(ang)
            r_in, r_out, hz = 0.58, 0.94, 0.16
            w_t = 0.078
            tx, ty = -sa * w_t, ca * w_t
            c_verts = np.array(
                [
                    [ca * r_in - tx, sa * r_in - ty, hz],
                    [ca * r_out - tx, sa * r_out - ty, hz],
                    [ca * r_out + tx, sa * r_out + ty, hz],
                    [ca * r_in + tx, sa * r_in + ty, hz],
                    [ca * r_in - tx, sa * r_in - ty, -hz],
                    [ca * r_out - tx, sa * r_out - ty, -hz],
                    [ca * r_out + tx, sa * r_out + ty, -hz],
                    [ca * r_in + tx, sa * r_in + ty, -hz],
                ],
                dtype=np.float32,
            )
            c_edges = np.array(
                [
                    [0, 1], [1, 2], [2, 3], [3, 0],
                    [4, 5], [5, 6], [6, 7], [7, 4],
                    [0, 4], [1, 5], [2, 6], [3, 7],
                ],
                dtype=np.int32,
            )
            c_faces = [(0, 1, 2, 3), (4, 5, 6, 7), (1, 2, 6, 5), (0, 3, 7, 4)]
            coil_meshes.append((c_verts, c_edges, c_faces))
        vc, ec, fc = _merge_meshes(coil_meshes)
        parts.append(
            HoloPart(
                name=label,
                specs="5x EM COILS | FIELD: 14.8 TESLA | NOMINAL",
                vertices=vc,
                edges=ec,
                faces=fc,
                explode_vec=np.array([0.0, exp_y, 0.25 if bank_idx == 0 else -0.25], dtype=np.float32),
                role="accent",
            )
        )

    # 4. Outer Titanium Containment Housing
    v_h1, e_h1, f_h1 = _cylinder(1.05, 1.05, 0.20, -0.20, 20)
    v_h2, e_h2 = _ring(0.95, 20, 0.24)
    v_h3, e_h3 = _ring(0.95, 20, -0.24)
    v_house, e_house, f_house = _merge_meshes([(v_h1, e_h1, f_h1), (v_h2, e_h2, []), (v_h3, e_h3, [])])
    parts.append(
        HoloPart(
            name="TITANIUM HOUSING",
            specs="ALLOY: Ti-6Al-4V | SHIELDING: 100%",
            vertices=v_house,
            edges=e_house,
            faces=f_house,
            explode_vec=np.array([0.0, 0.0, -0.62], dtype=np.float32),
            role="primary",
        )
    )

    # 5. Rear Plasma Heat Sink Ring
    v_sink, e_sink, f_sink = _cylinder(0.70, 0.50, -0.22, -0.44, 12)
    parts.append(
        HoloPart(
            name="THERMAL DISSIPATOR",
            specs="COOLANT: CRYO-LOOP | LOAD: 24%",
            vertices=v_sink,
            edges=e_sink,
            faces=f_sink,
            explode_vec=np.array([0.0, 0.0, -1.12], dtype=np.float32),
            role="primary",
        )
    )

    # 6. Counter-Rotating Outer Calibration Gyro Ring
    v_g1, e_g1 = _ring(1.28, 36, 0.0)
    tick_v = []
    tick_e = []
    base_n = len(v_g1)
    for i in range(12):
        a = (i / 12.0) * math.tau
        tick_v.append([math.cos(a) * 1.23, math.sin(a) * 1.23, 0.0])
        tick_v.append([math.cos(a) * 1.39, math.sin(a) * 1.39, 0.0])
        tick_e.append([base_n + i * 2, base_n + i * 2 + 1])
    v_gyro = np.vstack([v_g1, np.array(tick_v, dtype=np.float32)])
    e_gyro = np.vstack([e_g1, np.array(tick_e, dtype=np.int32)])
    parts.append(
        HoloPart(
            name="CALIBRATION GYRO",
            specs="SYNC: 0.002 ms | PHASE ALIGNED",
            vertices=v_gyro,
            edges=e_gyro,
            explode_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            role="ring",
            spin_axis="z",
            spin_speed=-0.55,
        )
    )

    return HoloAssembly(
        code="MK-LXXXV",
        title="ARC REACTOR",
        subtitle="NEW-ELEMENT CLEAN FUSION CORE",
        parts=parts,
    )


def build_ironman_helmet() -> HoloAssembly:
    """Iron Man Mark VII Armored Helmet — sculpted volumetric translucent faceplate & glowing optical slits."""
    parts: list[HoloPart] = []

    def mirror_mesh(
        half_pts: list[tuple[float, float, float]],
        half_edges: list[tuple[int, int]],
        cross_indices: list[int],
        half_faces: list[tuple[int, ...]] | None = None,
        center_faces: list[tuple[int, int]] | None = None,
    ):
        n = len(half_pts)
        right = np.array(half_pts, dtype=np.float32)
        left = right.copy()
        left[:, 0] *= -1.0
        verts = np.vstack([right, left])
        edges = list(half_edges) + [(a + n, b + n) for a, b in half_edges] + [(i, i + n) for i in cross_indices]
        faces: list[tuple[int, ...]] = []
        if half_faces:
            for poly in half_faces:
                faces.append(poly)
                faces.append(tuple(idx + n for idx in poly))
        if center_faces:
            for a, b in center_faces:
                faces.append((a, b, b + n, a + n))
        return verts, np.array(edges, dtype=np.int32), faces

    # 1. Iconic Sculpted Gold Faceplate with translucent armor panels
    fp_pts = [
        (0.24, -0.78, 0.44),   # 0 top forehead outer
        (0.46, -0.58, 0.36),   # 1 temple upper
        (0.56, -0.22, 0.34),   # 2 brow outer
        (0.20, -0.26, 0.62),   # 3 brow inner
        (0.14, -0.05, 0.68),   # 4 nose bridge
        (0.52, 0.08, 0.40),    # 5 cheek outer
        (0.32, 0.16, 0.60),    # 6 cheek inner
        (0.40, 0.44, 0.42),    # 7 mouth corner
        (0.18, 0.40, 0.62),    # 8 upper lip
        (0.24, 0.72, 0.48),    # 9 chin outer
    ]
    fp_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (2, 5), (3, 4), (4, 6), (5, 6), (2, 6),
        (5, 7), (6, 8), (7, 8), (7, 9), (8, 9),
    ]
    fp_faces = [(0, 1, 2, 3), (2, 5, 6), (4, 6, 8), (5, 7, 8, 6), (7, 9, 8)]
    fp_center = [(0, 3), (3, 4), (4, 8), (8, 9)]
    v_fp, e_fp, f_fp = mirror_mesh(fp_pts, fp_edges, [0, 3, 4, 8, 9], fp_faces, fp_center)
    parts.append(
        HoloPart(
            name="GOLD-TI FACEPLATE",
            specs="ALLOY: Au-Ti | SEAL: HERMETIC 100%",
            vertices=v_fp,
            edges=e_fp,
            faces=f_fp,
            explode_vec=np.array([0.0, -0.08, 0.95], dtype=np.float32),
            role="accent",
        )
    )

    # 2. Glowing HUD Eye Slits (bright filled glowing optics!)
    eye_pts = [
        (0.18, -0.18, 0.65),
        (0.44, -0.24, 0.49),
        (0.42, -0.10, 0.51),
        (0.19, -0.09, 0.66),
    ]
    eye_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    v_eye, e_eye, f_eye = mirror_mesh(eye_pts, eye_edges, [], [(0, 1, 2, 3)])
    parts.append(
        HoloPart(
            name="OPTICAL HUD ARRAY",
            specs="J.A.R.V.I.S. AR | TARGET LOCK: ACTIVE",
            vertices=v_eye,
            edges=e_eye,
            faces=f_eye,
            explode_vec=np.array([0.0, 0.0, 0.52], dtype=np.float32),
            role="core",
        )
    )

    # 3. Cranium Armor Dome Shell
    dome_pts = [
        (0.24, -0.82, 0.36),   # 0 front ridge
        (0.54, -0.62, 0.22),   # 1 side brow
        (0.68, -0.24, 0.02),   # 2 mid side
        (0.32, -0.96, -0.12),  # 3 crown peak
        (0.62, -0.58, -0.45),  # 4 upper rear
        (0.68, -0.08, -0.56),  # 5 mid rear
        (0.46, 0.46, -0.52),   # 6 nape
    ]
    dome_edges = [
        (0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (2, 5), (3, 4), (4, 5), (5, 6), (2, 6),
    ]
    dome_faces = [(0, 1, 3), (1, 2, 4), (1, 3, 4), (2, 4, 5), (2, 5, 6)]
    dome_center = [(0, 3), (3, 4), (4, 5), (5, 6)]
    v_dome, e_dome, f_dome = mirror_mesh(dome_pts, dome_edges, [0, 3, 4, 5, 6], dome_faces, dome_center)
    parts.append(
        HoloPart(
            name="CRANIUM ARMOR DOME",
            specs="IMPACT RATING: 420 MPa | INTEGRITY 100%",
            vertices=v_dome,
            edges=e_dome,
            faces=f_dome,
            explode_vec=np.array([0.0, -0.65, -0.35], dtype=np.float32),
            role="primary",
        )
    )

    # 4. Lower Jaw Mandible Guard
    jaw_pts = [
        (0.56, 0.14, 0.26),
        (0.48, 0.56, 0.24),
        (0.24, 0.80, 0.44),
        (0.58, 0.34, -0.16),
    ]
    jaw_edges = [(0, 1), (1, 2), (0, 3), (1, 3)]
    v_jaw, e_jaw, f_jaw = mirror_mesh(jaw_pts, jaw_edges, [2], [(0, 1, 3), (0, 1, 2)])
    parts.append(
        HoloPart(
            name="MANDIBLE CHIN GUARD",
            specs="SERVO ACTUATORS: 2x | LOCKED",
            vertices=v_jaw,
            edges=e_jaw,
            faces=f_jaw,
            explode_vec=np.array([0.0, 0.72, 0.22], dtype=np.float32),
            role="primary",
        )
    )

    # 5. Left & Right Acoustic/Comms Ear Transducers
    for sign, label in ((-1.0, "COMMS TRANSDUCER-L"), (1.0, "COMMS TRANSDUCER-R")):
        ang = np.linspace(0.0, math.tau, 12, endpoint=False)
        outer = np.stack([np.full(12, sign * 0.72), np.sin(ang) * 0.22, np.cos(ang) * 0.22 - 0.06], axis=1).astype(np.float32)
        inner = np.stack([np.full(12, sign * 0.78), np.sin(ang) * 0.11, np.cos(ang) * 0.11 - 0.06], axis=1).astype(np.float32)
        e12 = np.array([[i, (i + 1) % 12] for i in range(12)], dtype=np.int32)
        spokes = np.array([[i, i + 12] for i in range(0, 12, 3)], dtype=np.int32)
        v_ear = np.vstack([outer, inner])
        e_ear = np.vstack([e12, e12 + 12, spokes])
        parts.append(
            HoloPart(
                name=label,
                specs="SAT-LINK: ENCRYPTED | 12.4 GHz",
                vertices=v_ear,
                edges=e_ear,
                explode_vec=np.array([sign * 0.85, 0.0, 0.0], dtype=np.float32),
                role="ring",
            )
        )

    return HoloAssembly(
        code="MK-VII",
        title="IRON MAN HELMET",
        subtitle="TACTICAL HUD & ARMOR TELEMETRY",
        parts=parts,
    )


def build_stark_earth() -> HoloAssembly:
    """3D Stark Global Defense Globe — Lat/Lon Geodesic Earth + 3 Orbiting Defense Satellites + Orbital Rings."""
    parts: list[HoloPart] = []

    # 1. Geodesic 3D Globe (latitude parallels + longitude meridians)
    globe_meshes = []
    r_earth = 0.88
    # 5 latitude rings (-55, -28, 0, +28, +55 deg)
    for lat_deg in (-55, -28, 0, 28, 55):
        lat = math.radians(lat_deg)
        r_lat = r_earth * math.cos(lat)
        y_lat = r_earth * math.sin(lat)
        n_seg = 24
        ang = np.linspace(0.0, math.tau, n_seg, endpoint=False)
        v = np.stack([np.cos(ang) * r_lat, np.full(n_seg, y_lat), np.sin(ang) * r_lat], axis=1).astype(np.float32)
        e = np.array([[i, (i + 1) % n_seg] for i in range(n_seg)], dtype=np.int32)
        globe_meshes.append((v, e, []))

    # 8 longitude meridian arcs
    for lon_i in range(8):
        lon = (lon_i / 8.0) * math.pi
        n_m = 20
        th = np.linspace(0.0, math.tau, n_m, endpoint=False)
        v = np.stack([np.cos(th) * r_earth * math.cos(lon), np.sin(th) * r_earth, np.cos(th) * r_earth * math.sin(lon)], axis=1).astype(np.float32)
        e = np.array([[i, (i + 1) % n_m] for i in range(n_m)], dtype=np.int32)
        globe_meshes.append((v, e, []))

    v_g, e_g, _ = _merge_meshes(globe_meshes)
    parts.append(
        HoloPart(
            name="PLANETARY GEODESIC GRID",
            specs="STARK-NET: 100% COVERAGE | 194 NODES",
            vertices=v_g,
            edges=e_g,
            explode_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            role="primary",
            spin_axis="y",
            spin_speed=0.22,
        )
    )

    # 2. Inner Planetary Core Beacon
    v_ic, e_ic, f_ic = _icosahedron(0.32)
    parts.append(
        HoloPart(
            name="GEOMAGNETIC CORE",
            specs="MAG-FIELD: 48 uT | SYNC LOCKED",
            vertices=v_ic,
            edges=e_ic,
            faces=f_ic,
            explode_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            role="core",
            spin_axis="y",
            spin_speed=-0.65,
        )
    )

    # 3. 3 Orbiting Stark Defense Satellites (E.D.I.T.H. / VERONICA / FRIDAY) with solar wings & surface laser link!
    sat_specs = (
        ("VERONICA ORBITAL-01", "ALT: 420 km | HULKBUSTER POD READY", 0.0, 0.35, 0.62),
        ("E.D.I.T.H. SAT-02", "ALT: 580 km | DRONE SWARM STANDBY", 2.1, -0.45, -0.50),
        ("STARK-LINK SAT-03", "ALT: 710 km | QUANTUM RELAY ONLINE", 4.2, 0.25, 0.42),
    )
    for name, spec, phase, y_off, spin_s in sat_specs:
        r_sat = 1.24
        sx, sy, sz = math.cos(phase) * r_sat, y_off, math.sin(phase) * r_sat
        # Satellite core diamond + twin solar panel wings + laser uplink beam down to Earth surface
        tx, ty, tz = -math.sin(phase), 0.0, math.cos(phase)
        s_verts = np.array(
            [
                [sx, sy, sz],                             # 0 hub center
                [sx + tx * 0.24, sy - 0.07, sz + tz * 0.24],  # 1 wing R top
                [sx + tx * 0.24, sy + 0.07, sz + tz * 0.24],  # 2 wing R bot
                [sx - tx * 0.24, sy - 0.07, sz - tz * 0.24],  # 3 wing L top
                [sx - tx * 0.24, sy + 0.07, sz - tz * 0.24],  # 4 wing L bot
                [sx * 0.70, sy * 0.65, sz * 0.70],        # 5 surface laser target lock!
            ],
            dtype=np.float32,
        )
        s_edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0], [0, 5]], dtype=np.int32)
        s_faces = [(0, 1, 2), (0, 3, 4)]
        parts.append(
            HoloPart(
                name=name,
                specs=spec,
                vertices=s_verts,
                edges=s_edges,
                faces=s_faces,
                explode_vec=np.array([math.cos(phase) * 0.75, y_off * 0.6, math.sin(phase) * 0.75], dtype=np.float32),
                role="accent",
                spin_axis="y",
                spin_speed=spin_s,
            )
        )

    # 4. Equatorial Orbital Defense Ring
    v_r, e_r = _ring(1.26, 40, 0.0)
    v_eq = np.stack([v_r[:, 0], np.zeros(40, dtype=np.float32), v_r[:, 1]], axis=1)
    parts.append(
        HoloPart(
            name="ORBITAL DEFENSE RING",
            specs="PERIMETER: SECURE | 0 ANOMALIES",
            vertices=v_eq,
            edges=e_r,
            explode_vec=np.array([0.0, -0.65, 0.0], dtype=np.float32),
            role="ring",
            spin_axis="y",
            spin_speed=-0.30,
        )
    )

    return HoloAssembly(
        code="E.D.I.T.H.",
        title="STARK GLOBAL MAP",
        subtitle="ORBITAL DEFENSE & SATELLITE GRID",
        parts=parts,
    )


def build_tesseract_4d() -> HoloAssembly:
    """True 4D Rotating Tesseract Hypercube with translucent inner 4D cube faces + Containment Matrix."""
    parts: list[HoloPart] = []

    verts_4d = np.array(
        [[x, y, z, w] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1) for w in (-1, 1)],
        dtype=np.float32,
    ) * 0.56
    edges_4d = []
    for i in range(16):
        for j in range(i + 1, 16):
            if bin(i ^ j).count("1") == 1:
                edges_4d.append([i, j])
    # 6 translucent inner 4D-cube faces (w = -1 cell)
    faces_4d = [
        (0, 2, 6, 4), (8, 10, 14, 12),
        (0, 4, 12, 8), (2, 6, 14, 10),
        (0, 2, 10, 8), (4, 6, 14, 12),
    ]
    parts.append(
        HoloPart(
            name="4D TESSERACT MATRIX",
            specs="DIMENSION: R4 -> R3 | SPACE STONE",
            vertices=verts_4d[:, :3].copy(),
            edges=np.array(edges_4d, dtype=np.int32),
            faces=faces_4d,
            explode_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            role="core",
            is_4d=True,
            verts_4d=verts_4d,
        )
    )

    for sign, label in ((-1.0, "CONTAINMENT APEX-N"), (1.0, "CONTAINMENT APEX-S")):
        r = 1.12
        v_oct = np.array(
            [
                [0.0, sign * r * 1.18, 0.0],
                [r, sign * 0.12, 0.0],
                [0.0, sign * 0.12, r],
                [-r, sign * 0.12, 0.0],
                [0.0, sign * 0.12, -r],
            ],
            dtype=np.float32,
        )
        e_oct = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]], dtype=np.int32)
        f_oct = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)]
        parts.append(
            HoloPart(
                name=label,
                specs="GAMMA FLUX: 9.2 MeV | CONTAINED",
                vertices=v_oct,
                edges=e_oct,
                faces=f_oct,
                explode_vec=np.array([0.0, sign * 0.80, 0.0], dtype=np.float32),
                role="primary",
            )
        )

    v_rx, e_rx = _ring(1.26, 32, 0.0)
    v_xz = np.stack([v_rx[:, 0], np.zeros(32, dtype=np.float32), v_rx[:, 1]], axis=1)
    parts.append(
        HoloPart(
            name="ORBITAL GIMBAL-X",
            specs="ROTATION: 48 RPM | GRAV-LOCKED",
            vertices=v_xz,
            edges=e_rx,
            explode_vec=np.array([0.75, 0.0, 0.0], dtype=np.float32),
            role="accent",
            spin_axis="y",
            spin_speed=0.75,
        )
    )
    v_yz = np.stack([np.zeros(32, dtype=np.float32), v_rx[:, 0], v_rx[:, 1]], axis=1)
    parts.append(
        HoloPart(
            name="ORBITAL GIMBAL-Y",
            specs="ROTATION: -36 RPM | SYNCED",
            vertices=v_yz,
            edges=e_rx,
            explode_vec=np.array([-0.75, 0.0, 0.0], dtype=np.float32),
            role="ring",
            spin_axis="x",
            spin_speed=-0.60,
        )
    )

    return HoloAssembly(
        code="4D-CUBE",
        title="TESSERACT HYPERCUBE",
        subtitle="4D STEREOGRAPHIC PROJECTION",
        parts=parts,
    )


def build_quantum_core() -> HoloAssembly:
    """Stark Quantum Engine — Twin Helical Coils + Faceted Singularity + 4 Translucent Ion Wings."""
    parts: list[HoloPart] = []

    v_ico, e_ico, f_ico = _icosahedron(0.36)
    parts.append(
        HoloPart(
            name="QUANTUM SINGULARITY",
            specs="PLANCK COHERENCE: 99.97% | LOCKED",
            vertices=v_ico,
            edges=e_ico,
            faces=f_ico,
            explode_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            role="core",
            spin_axis="y",
            spin_speed=1.6,
        )
    )

    n_h = 28
    ts = np.linspace(-0.95, 0.95, n_h)
    ang = np.linspace(0.0, math.tau * 2.0, n_h)
    h1 = np.stack([np.cos(ang) * 0.48, ts, np.sin(ang) * 0.48], axis=1).astype(np.float32)
    h2 = np.stack([np.cos(ang + math.pi) * 0.48, ts, np.sin(ang + math.pi) * 0.48], axis=1).astype(np.float32)
    v_hel = np.vstack([h1, h2])
    e_hel = (
        [[i, i + 1] for i in range(n_h - 1)]
        + [[n_h + i, n_h + i + 1] for i in range(n_h - 1)]
        + [[i, n_h + i] for i in range(0, n_h, 3)]
    )
    parts.append(
        HoloPart(
            name="DOUBLE-HELIX CONDUIT",
            specs="PARTICLE BEAM: 0.94c | ALIGNED",
            vertices=v_hel,
            edges=np.array(e_hel, dtype=np.int32),
            explode_vec=np.array([0.0, 0.0, 0.65], dtype=np.float32),
            role="accent",
            spin_axis="y",
            spin_speed=0.9,
        )
    )

    for k in range(4):
        a = k * (math.pi * 0.5) + math.pi * 0.25
        ca, sa = math.cos(a), math.sin(a)
        px, pz = -sa * 0.10, ca * 0.10
        w_verts = np.array(
            [
                [ca * 0.62, -0.30, sa * 0.62],
                [ca * 1.24, -0.52, sa * 1.24],
                [ca * 1.32, 0.00, sa * 1.32],
                [ca * 1.24, 0.52, sa * 1.24],
                [ca * 0.62, 0.30, sa * 0.62],
                [ca * 0.95 + px, 0.0, sa * 0.95 + pz],
                [ca * 0.95 - px, 0.0, sa * 0.95 - pz],
            ],
            dtype=np.float32,
        )
        w_edges = np.array(
            [
                [0, 1], [1, 2], [2, 3], [3, 4], [4, 0],
                [0, 5], [2, 5], [4, 5], [1, 6], [2, 6], [3, 6],
            ],
            dtype=np.int32,
        )
        w_faces = [(0, 1, 2, 5), (2, 3, 4, 5), (0, 4, 5)]
        parts.append(
            HoloPart(
                name=f"ION WING ARRAY-0{k + 1}",
                specs="THRUST VECTOR: ONLINE | 1.8 MW",
                vertices=w_verts,
                edges=w_edges,
                faces=w_faces,
                explode_vec=np.array([ca * 0.85, 0.0, sa * 0.85], dtype=np.float32),
                role="primary",
            )
        )

    return HoloAssembly(
        code="Q-ENG",
        title="QUANTUM ENGINE",
        subtitle="HELIX ACCELERATOR & ION ARRAYS",
        parts=parts,
    )


def load_all_assemblies() -> list[HoloAssembly]:
    return [
        build_arc_reactor(),
        build_ironman_helmet(),
        build_stark_earth(),
        build_tesseract_4d(),
        build_quantum_core(),
    ]
