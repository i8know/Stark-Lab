import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd


@dataclass
class _SfxVoice:
    buf: np.ndarray
    pos: int
    gain_l: float
    gain_r: float


class StarkAudioEngine:
    """
    Procedural J.A.R.V.I.S. Holographic Lab Audio Engine v2:
    - Continuous low-latency stereo stream (44100 Hz)
    - Velocity-reactive holographic kinetic hum (pitch & shimmer react when you spin the 3D hologram!)
    - Crisp sci-fi SFX: explode/assemble servo, HUD target-lock chirp, component isolate sweep,
      palm projector power-up, and holographic model materialize chord
    - Live oscilloscope waveform buffer for J.A.R.V.I.S. telemetry
    """

    def __init__(self, sample_rate: int = 44100, blocksize: int = 512, headless: bool = False):
        self.sr = sample_rate
        self.muted = False
        self.ambient_hum = False
        self._spin_energy = 0.0          # [0..1] fed live by 3D hologram angular velocity!
        self._spin_smooth = 0.0
        self._hum_phase = 0.0
        self._kinetic_phase = 0.0
        self._lock = threading.Lock()
        self._voices: list[_SfxVoice] = []
        self._wave_buf = np.zeros(512, dtype=np.float32)

        self._sfx_cache = {
            "explode": self._make_explode_sfx(opening=True),
            "assemble": self._make_explode_sfx(opening=False),
            "lock": self._make_scan_lock_sfx(),
            "switch": self._make_model_switch_sfx(),
            "isolate": self._make_isolate_sfx(),
            "beam": self._make_beam_sfx(),
            "tick": self._make_ui_tick_sfx(),
        }

        self._stream: sd.OutputStream | None = None
        if not headless:
            try:
                self._stream = sd.OutputStream(
                    samplerate=sample_rate,
                    blocksize=blocksize,
                    channels=2,
                    dtype="float32",
                    callback=self._callback,
                    latency="low",
                )
                self._stream.start()
            except Exception as e:
                print(f"[StarkAudio] Audio unavailable ({e}); running silent.")
                self._stream = None

    def set_spin_velocity(self, angular_speed: float) -> None:
        """Feeds 3D hologram spin speed so kinetic holographic resonance subtly hums as you spin it."""
        self._spin_energy = float(np.clip((angular_speed - 0.55) / 5.5, 0.0, 1.0))

    def _make_explode_sfx(self, opening: bool) -> np.ndarray:
        sr = self.sr
        dur = 0.44
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        f_start, f_end = (170.0, 780.0) if opening else (720.0, 145.0)
        freq = f_start + (f_end - f_start) * (t / dur)
        phase = np.cumsum(2.0 * np.pi * freq / sr)
        servo = np.sin(phase) * 0.36 + np.sin(2.0 * phase) * 0.20
        rng = np.random.default_rng(42 if opening else 84)
        air = np.convolve(rng.standard_normal(len(t)).astype(np.float32) * 0.14, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        env = np.clip(t / 0.02, 0.0, 1.0) * np.exp(-t * 4.8) * np.clip((dur - t) / 0.04, 0.0, 1.0)
        return (np.tanh((servo + air) * env * 1.45) * 0.62).astype(np.float32)

    def _make_scan_lock_sfx(self) -> np.ndarray:
        sr = self.sr
        dur = 0.18
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        b1 = np.sin(2.0 * np.pi * 1680.0 * t) * np.exp(-t * 36.0) * (t < 0.07)
        t2 = np.maximum(0.0, t - 0.065)
        b2 = np.sin(2.0 * np.pi * 2240.0 * t2) * np.exp(-t2 * 30.0) * (t >= 0.065)
        return ((b1 + b2) * 0.46).astype(np.float32)

    def _make_isolate_sfx(self) -> np.ndarray:
        sr = self.sr
        dur = 0.36
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        # Sleek sci-fi focus zoom harmonic chime
        f = 440.0 + 660.0 * (1.0 - np.exp(-t * 9.0))
        ph = np.cumsum(2.0 * np.pi * f / sr)
        tone = (np.sin(ph) * 0.38 + np.sin(2.0 * ph) * 0.18) * np.exp(-t * 6.5) * np.clip(t / 0.01, 0.0, 1.0)
        return (np.tanh(tone * 1.3) * 0.52).astype(np.float32)

    def _make_beam_sfx(self) -> np.ndarray:
        sr = self.sr
        dur = 0.48
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        # Palm holoprojector charge-up resonant chord
        f = 130.0 + 290.0 * (t / dur)
        ph = np.cumsum(2.0 * np.pi * f / sr)
        s = (np.sin(ph) * 0.35 + np.sin(3.0 * ph) * 0.18 + np.sin(2.0 * np.pi * 880.0 * t) * 0.14)
        env = np.clip(t / 0.03, 0.0, 1.0) * np.exp(-t * 4.2) * np.clip((dur - t) / 0.05, 0.0, 1.0)
        return (np.tanh(s * env * 1.4) * 0.56).astype(np.float32)

    def _make_model_switch_sfx(self) -> np.ndarray:
        sr = self.sr
        dur = 0.58
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        sweep = np.sin(2.0 * np.pi * (240.0 + 920.0 * (t / dur)) * t) * 0.25 * np.exp(-t * 5.0)
        chord = (
            np.sin(2.0 * np.pi * 523.25 * t) * 0.24
            + np.sin(2.0 * np.pi * 783.99 * t) * 0.20
            + np.sin(2.0 * np.pi * 1046.5 * t) * 0.18
        ) * np.clip(t / 0.02, 0.0, 1.0) * np.exp(-t * 4.5)
        return (np.tanh((sweep + chord) * 1.3) * 0.58).astype(np.float32)

    def _make_ui_tick_sfx(self) -> np.ndarray:
        sr = self.sr
        dur = 0.05
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        return (np.sin(2.0 * np.pi * 1950.0 * t) * np.exp(-t * 85.0) * 0.34).astype(np.float32)

    def play(self, name: str, pan: float = 0.5, gain: float = 0.90) -> None:
        if self.muted:
            return
        buf = self._sfx_cache.get(name)
        if buf is None:
            return
        p = float(np.clip(pan, 0.1, 0.9))
        v = _SfxVoice(buf=buf, pos=0, gain_l=gain * (1.0 - p * 0.4), gain_r=gain * (0.6 + p * 0.4))
        with self._lock:
            if len(self._voices) >= 16:
                self._voices.pop(0)
            self._voices.append(v)

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        mix_l = np.zeros(frames, dtype=np.float32)
        mix_r = np.zeros(frames, dtype=np.float32)

        if not self.muted:
            # 1. Optional subtle holotable hum
            if self.ambient_hum:
                t_idx = np.arange(frames, dtype=np.float32)
                ph = self._hum_phase + 2.0 * np.pi * 78.0 * t_idx / self.sr
                self._hum_phase = float((ph[-1] + 2.0 * np.pi * 78.0 / self.sr) % (2.0 * np.pi))
                hum = (np.sin(ph) * 0.045 + np.sin(ph * 2.0) * 0.022).astype(np.float32)
                mix_l += hum
                mix_r += hum

            # 2. Velocity-reactive kinetic spin resonance (subtly whirs when you spin hologram fast!)
            self._spin_smooth += (self._spin_energy - self._spin_smooth) * 0.18
            if self._spin_smooth > 0.03:
                t_idx = np.arange(frames, dtype=np.float32)
                kf = 165.0 + 310.0 * self._spin_smooth
                kph = self._kinetic_phase + 2.0 * np.pi * kf * t_idx / self.sr
                self._kinetic_phase = float((kph[-1] + 2.0 * np.pi * kf / self.sr) % (2.0 * np.pi))
                whir = (np.sin(kph) * 0.08 + np.sin(2.0 * kph) * 0.04).astype(np.float32) * self._spin_smooth
                mix_l += whir
                mix_r += whir

        with self._lock:
            alive: list[_SfxVoice] = []
            for v in self._voices:
                rem = len(v.buf) - v.pos
                if rem <= 0:
                    continue
                n = min(frames, rem)
                seg = v.buf[v.pos : v.pos + n]
                mix_l[:n] += seg * v.gain_l
                mix_r[:n] += seg * v.gain_r
                v.pos += n
                if v.pos < len(v.buf):
                    alive.append(v)
            self._voices = alive

        out_l = np.tanh(mix_l) * 0.85
        out_r = np.tanh(mix_r) * 0.85
        outdata[:, 0] = out_l
        outdata[:, 1] = out_r

        mono = (out_l + out_r) * 0.5
        n_m = min(len(mono), len(self._wave_buf))
        self._wave_buf = np.roll(self._wave_buf, -n_m)
        self._wave_buf[-n_m:] = mono[-n_m:]

    def get_waveform(self, n_points: int = 80) -> np.ndarray:
        step = max(1, len(self._wave_buf) // n_points)
        return self._wave_buf[::step][:n_points].copy()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
