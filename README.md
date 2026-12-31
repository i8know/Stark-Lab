# StarkLab — J.A.R.V.I.S. Interactive 3D Hologram Lab

Laboratorium hologram 3D volumetrik interaktif ala **Tony Stark / J.A.R.V.I.S.** berbasis webcam real-time, MediaPipe `HandLandmarker`, shading kaca holografik 3D/4D dengan *animated scanlines* & 56 partikel orbital, *Palm Projector Beam*, dan audio sci-fi kinetik.

## 5 Model Hologram 3D Multi-Komponen
1. **MK-LXXXV Arc Reactor** — Inti *Vibranium-Synth* berfaset, *Triangular Aperture* kaca tembus pandang, 10 *Toroidal Field Coils*, *Titanium Housing*, *Thermal Dissipator*, & *Calibration Gyro*.
2. **MK-VII Iron Man Helmet** — *Gold-Ti Faceplate* ber-panel 3D volumetrik, *Optical HUD Array* mata menyala, *Cranium Armor Dome*, *Mandible Chin Guard*, & *Comms Transducers*.
3. **E.D.I.T.H. Stark Global Map** — Bola bumi holografik 3D geodesik dengan inti geomagnetik + 3 satelit pertahanan (*Veronica*, *E.D.I.T.H.*, *Stark-Link*) mengorbit dengan sinar laser ke permukaan!
4. **4D Tesseract Hypercube** — Kubus 4D sungguhan berputar di bidang `XW/ZW` (`R4 → R3`) dengan dinding kaca 4D di dalam sangkar oktahedral & gimbal.
5. **Quantum Engine** — *Singularity Core*, *Double-Helix Accelerator*, & 4 *Ion Wing Arrays*.

## Instalasi & Cara Menjalankan

> Membutuhkan **Python 3.12** (MediaPipe Tasks API) dan webcam. File model `models/hand_landmarker.task` akan otomatis diunduh pada saat pertama kali dijalankan.

```bash
git clone https://github.com/i8know/Stark-Lab.git
cd Stark-Lab

# Menggunakan uv (disarankan)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python main.py
```

Atau dengan `venv` & `pip` standar:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Gestur Tangan & Kontrol Keyboard
- **Cubit 1 Tangan & Geser**: Putar hologram 360° dengan inersia & dengung kinetik responsif kecepatan
- **Cubit 2 Tangan & Tarik / Putar / Geser**: *Zoom* (`0.45× – 2.3×`), *Roll*, & **pindahkan hologram ke mana saja di ruangan**!
- **Buka Kedua Telapak & Rentangkan / Rapatkan**: **Exploded View** real-time
- **Palm Projector (`P` lalu buka 1 telapak)**: Hologram melayang tepat di atas telapak tanganmu dengan **sorotan sinar proyektor volumetrik**!
- **Tunjuk 1 Jari Telunjuk ke Komponen + tekan `I`**: **J.A.R.V.I.S. Target Lock & Isolate Component** (komponen lain jadi transparan redup sementara bagian terpilih disorot penuh!)
- **Peace Sign (`✌️` tahan 0.48 detik)** atau `M`: Ganti model hologram
- `E` : Toggle Explode | `V` : Toggle *Volumetric Glass* / *Wireframe* | `C` : Ganti tema warna | `R` : Reset posisi & sudut
- `A` : Toggle ambient hum | `S` : Mute SFX | `K` : Toggle reticle tangan | `H` : Toggle HUD | `F` : Fullscreen | `Q` / `ESC` : Keluar
