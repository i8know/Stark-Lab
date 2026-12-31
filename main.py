import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from hologram_models import load_all_assemblies
from stark_audio import StarkAudioEngine
from stark_gestures import StarkGestureController
from stark_renderer import StarkRenderer

WINDOW_NAME = "StarkLab - J.A.R.V.I.S. 3D Hologram Lab"
MODELS_DIR = Path(__file__).parent / "models"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

_LOW_LIGHT_LUT = np.array([min(255, int(((i / 255.0) ** 0.60) * 255)) for i in range(256)], dtype=np.uint8)


class ThreadedCamera:
    """Decouples webcam I/O so 3D holograms spin and explode smoothly at 60+ FPS."""

    def __init__(self, index: int = 0):
        self._cap = open_hd_camera(index)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id: int = 0
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def get_latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._frame is None:
                return None, 0
            return self._frame.copy(), self._frame_id

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


def ensure_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not HAND_MODEL_PATH.exists():
        print(f"[StarkLab] Downloading {HAND_MODEL_PATH.name}...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
    return HAND_MODEL_PATH


def get_screen_size() -> tuple[int, int]:
    if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl"):
        try:
            out = subprocess.check_output(["hyprctl", "monitors", "-j"], text=True, timeout=1.0)
            mons = json.loads(out)
            focused = next((m for m in mons if m.get("focused")), mons[0] if mons else None)
            if focused:
                scale = float(focused.get("scale", 1.0) or 1.0)
                w = int(focused["width"] / scale)
                h = int(focused["height"] / scale)
                if w > 0 and h > 0:
                    return w, h
        except Exception:
            pass
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return 1920, 1080


def float_and_center_on_hyprland(window_title: str, target_w: int, target_h: int) -> None:
    """Floats, resizes to clean 16:9, and centers our OpenCV window on Hyprland."""
    if not (os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl")):
        return

    def _worker() -> None:
        for _ in range(30):
            try:
                out = subprocess.check_output(["hyprctl", "clients", "-j"], text=True, timeout=1.0)
                clients = json.loads(out)
                match = next((c for c in clients if c.get("title") == window_title), None)
                if match and match.get("address"):
                    addr = match["address"]
                    lua = (
                        f'hl.dispatch(hl.dsp.window.float({{window = "address:{addr}", state = true}}))\n'
                        f'hl.dispatch(hl.dsp.window.resize({{window = "address:{addr}", x = {target_w}, y = {target_h}, exact = true}}))\n'
                        f'hl.dispatch(hl.dsp.window.center({{window = "address:{addr}"}}))\n'
                        f'hl.dispatch(hl.dsp.window.bring_to_top({{window = "address:{addr}"}}))'
                    )
                    r = subprocess.run(
                        ["hyprctl", "eval", lua],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=1.0,
                    )
                    if r.returncode != 0:
                        batch = (
                            f"dispatch setfloating address:{addr} ; "
                            f"dispatch resizewindowpixel exact {target_w} {target_h},address:{addr} ; "
                            f"dispatch centerwindow"
                        )
                        subprocess.run(
                            ["hyprctl", "--batch", batch],
                            check=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.0,
                        )
                    return
            except Exception:
                pass
            time.sleep(0.05)

    threading.Thread(target=_worker, daemon=True).start()


def open_hd_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Webcam tidak bisa dibuka (index {index}).")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_SHARPNESS, 4)

    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    afps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[StarkLab] Webcam: {aw}x{ah} @ {afps:.0f}fps (MJPG, sharpness=4)")
    return cap


def enhance_clarity(frame: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.2, sigmaY=1.2)
    return cv2.addWeighted(frame, 1.20, blur, -0.20, 2)


def make_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    h, w = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (640, max(1, int(h * 640 / w))), interpolation=cv2.INTER_AREA) if w > 640 else frame_bgr
    if float(small.mean()) < 95.0:
        small = cv2.LUT(small, _LOW_LIGHT_LUT)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


def main() -> None:
    model_path = ensure_model()
    hand_opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    cam = ThreadedCamera(0)
    assemblies = load_all_assemblies()
    model_idx = 0
    ctrl = StarkGestureController()
    audio = StarkAudioEngine()
    renderer = StarkRenderer()
    renderer.trigger_materialize(assemblies[model_idx].title)
    audio.play("switch")

    last_cam_id = -1
    cached_live: np.ndarray | None = None
    cached_raw_hands = []

    show_hands = True
    show_hud = True
    clarity_on = True
    is_fullscreen = False
    window_centered = False

    screen_w, screen_h = get_screen_size()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)

    last_time = time.monotonic()
    fps = 55.0
    frame_ms = 11.0
    start_ms = int(time.monotonic() * 1000)
    last_hand_ts = -1

    def switch_model(step: int = 1) -> None:
        nonlocal model_idx
        model_idx = (model_idx + step) % len(assemblies)
        ctrl.target_explode = 0.0
        ctrl.isolated_part = None
        renderer.trigger_materialize(assemblies[model_idx].title)
        audio.play("switch")

    print("[StarkLab v2] J.A.R.V.I.S. 3D Hologram Lab online!")
    print("  - Cubit 1 tangan & geser           -> Putar hologram 360° (dengan inersia & hum kinetik)")
    print("  - Cubit 2 tangan & tarik/geser     -> Zoom + Roll + Pindahkan hologram ke mana saja!")
    print("  - Buka 2 telapak & rentangkan      -> Exploded View real-time")
    print("  - Tunjuk 1 telunjuk + tekan I      -> Scan & Isolasi 1 Komponen (J.A.R.V.I.S. Focus)")
    print("  - Tekan P lalu buka 1 telapak      -> PALM PROJECTOR (hologram melayang di atas telapak tangan!)")
    print("  - Peace Sign (V) / tombol M        -> Ganti 5 Model (Arc Reactor, Helmet, Stark Earth, Tesseract 4D, Quantum)")

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(hand_opts) as hand_lm:
            while True:
                raw_frame, cam_id = cam.get_latest()
                if raw_frame is None:
                    time.sleep(0.005)
                    continue

                loop_t0 = time.perf_counter()
                now = time.monotonic()
                dt = max(now - last_time, 1e-4)
                last_time = now
                fps = 0.90 * fps + 0.10 * (1.0 / dt)

                new_cam = (cam_id != last_cam_id)
                if new_cam or cached_live is None:
                    last_cam_id = cam_id
                    proc = cv2.flip(raw_frame, 1)
                    if clarity_on:
                        proc = enhance_clarity(proc)
                    cached_live = proc

                live = cached_live
                h, w = live.shape[:2]

                if new_cam:
                    ts_ms = max(last_hand_ts + 1, int(now * 1000) - start_ms)
                    last_hand_ts = ts_ms
                    res = hand_lm.detect_for_video(make_mp_image(live), ts_ms)
                    cached_raw_hands = res.hand_landmarks

                ctrl_out = ctrl.update(cached_raw_hands, w, h, dt, now, fresh_hands=new_cam)
                audio.set_spin_velocity(ctrl_out.angular_speed)
                if ctrl_out.switch_model_triggered:
                    switch_model(1)
                if ctrl_out.explode_delta_event == "exploded":
                    audio.play("explode")
                    renderer.trigger_burst()
                    renderer.log("> SCHEMATIC: EXPLODED VIEW")
                elif ctrl_out.explode_delta_event == "assembled":
                    audio.play("assemble")
                    renderer.log("> SCHEMATIC: ASSEMBLED")

                display = renderer.render(
                    frame=live,
                    assembly=assemblies[model_idx],
                    ctrl=ctrl,
                    ctrl_out=ctrl_out,
                    audio=audio,
                    dt=dt,
                    fps=fps,
                    frame_ms=frame_ms,
                    show_hands=show_hands,
                    show_hud=show_hud,
                )

                loop_ms = (time.perf_counter() - loop_t0) * 1000.0
                frame_ms = 0.85 * frame_ms + 0.15 * loop_ms

                if not window_centered:
                    target_w = min(int(screen_w * 0.72), 1152)
                    target_h = int(target_w * (h / max(w, 1)))
                    if target_h > int(screen_h * 0.80):
                        target_h = int(screen_h * 0.80)
                        target_w = int(target_h * (w / max(h, 1)))
                    win_x = max(0, (screen_w - target_w) // 2)
                    win_y = max(0, (screen_h - target_h) // 2)
                    cv2.resizeWindow(WINDOW_NAME, target_w, target_h)
                    cv2.moveWindow(WINDOW_NAME, win_x, win_y)

                cv2.imshow(WINDOW_NAME, display)

                if not window_centered:
                    cv2.waitKey(1)
                    cv2.moveWindow(WINDOW_NAME, win_x, win_y)
                    float_and_center_on_hyprland(WINDOW_NAME, target_w, target_h)
                    window_centered = True

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("m"):
                    switch_model(1)
                elif key == ord("p"):
                    ctrl.palm_projector_mode = not ctrl.palm_projector_mode
                    if not ctrl.palm_projector_mode:
                        ctrl.target_offset_x = 0.0
                        ctrl.target_offset_y = 0.0
                        ctrl.target_scale = 1.0
                        audio.play("tick")
                        renderer.log("> PALM PROJECTOR: OFF")
                    else:
                        audio.play("beam")
                        renderer.log("> PALM PROJECTOR: ENGAGED")
                elif key == ord("i"):
                    # Isolate currently target-locked component (or cycle/clear isolation!)
                    if renderer.locked_part_name is not None and ctrl.isolated_part != renderer.locked_part_name:
                        ctrl.isolated_part = renderer.locked_part_name
                        audio.play("isolate")
                        renderer.log(f"> ISOLATE: {ctrl.isolated_part}")
                    elif ctrl.isolated_part is not None:
                        ctrl.isolated_part = None
                        audio.play("tick")
                        renderer.log("> ISOLATION CLEARED")
                    else:
                        # Isolate hero core/first part if no pointer lock active
                        ctrl.isolated_part = assemblies[model_idx].parts[0].name
                        audio.play("isolate")
                        renderer.log(f"> ISOLATE: {ctrl.isolated_part}")
                elif key == ord("v"):
                    renderer.volumetric_fill = not renderer.volumetric_fill
                    audio.play("tick")
                    renderer.log(f"> RENDER: {'VOLUMETRIC GLASS' if renderer.volumetric_fill else 'WIREFRAME'}")
                elif key == ord("e"):
                    opening = ctrl.toggle_explode()
                    audio.play("explode" if opening else "assemble")
                    if opening:
                        renderer.trigger_burst()
                    renderer.log("> EXPLODE: 100%" if opening else "> EXPLODE: 0% (ASSEMBLED)")
                elif key == ord("c"):
                    renderer.cycle_theme()
                    audio.play("tick")
                elif key == ord("r"):
                    ctrl.reset_view()
                    audio.play("tick")
                    renderer.log("> VIEW RESET")
                elif key == ord("a"):
                    audio.ambient_hum = not audio.ambient_hum
                    renderer.log(f"> HOLOTABLE HUM: {'ON' if audio.ambient_hum else 'OFF'}")
                elif key == ord("s"):
                    audio.muted = not audio.muted
                    renderer.log(f"> AUDIO SFX: {'MUTED' if audio.muted else 'ON'}")
                elif key == ord("k"):
                    show_hands = not show_hands
                elif key == ord("h"):
                    show_hud = not show_hud
                elif key == ord("f"):
                    is_fullscreen = not is_fullscreen
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                    )
    finally:
        audio.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
