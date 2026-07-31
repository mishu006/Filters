# AR Portal Filters 🌀✨

An interactive Real-Time Augmented Reality (AR) Portal application that tracks hands via webcam to render dynamic visual filters in mid-air.

> **👤 Original Project by**: [mishu006](https://github.com/mishu006)  
> **🛠️ Fixed, Modernized & Upgraded by**: [baraamallah](https://github.com/baraamallah)  
> 
> Upgraded to the latest **MediaPipe Tasks API** (`HandLandmarker`), resolving legacy `mp.solutions` deprecation errors, adding Python 3.13 compatibility, custom gesture controls, dynamic filter sizing, multi-level sensitivity adjustment, and an interactive settings menu.

---

## 🌟 Key Features

- **⚡ High-Sensitivity Hand Detection**: Powered by MediaPipe Tasks `HandLandmarker` API with optimized detection thresholds (`0.3`) for fast, responsive tracking even in low light or at long distances.
- **🌀 Dual-Hand AR Portal**: Pinch your thumb and index fingers on both hands to form a dynamic 4-corner AR portal.
- **✋ Single-Hand Filter Mode**: Raise just one hand to automatically anchor a scaled filter box to your hand.
- **🎨 8 Real-Time Visual Filters**:
  - `filtro_grid`: Cyberpunk neon grid overlay.
  - `filtro_1`: Segmented luminosity duotone.
  - `filtro_2`: Classic black & white halftone dot matrix.
  - `filtro_3`: RGB channel-shift chromatic aberration.
  - `filtro_5`: Thermal camera simulation (Jet colormap).
  - `filtro_6`: Vintage sepia with vignette and film noise.
  - `filtro_blanco`: Frosted glass blur effect.
  - `filtro_rosa`: Pink/magenta duotone halftone.
- **🤌 Multi-Gesture Filter Switching**:
  - **Single-Hand Pinch**: Pinch index & thumb tips on *either hand* to change filters.
  - **Two-Hand Clap**: Bring both hands close together to cycle filters.
- **🎚️ 5-Level Adjustable Sensitivity**: Tune gesture responsiveness from `1-Low` to `5-Ultra`.
- **🔍 Dynamic Filter Sizing**: Dynamically shrink (`0.4x`) or enlarge (`4.0x`) the filter size in real time.
- **⚙️ On-Screen Interactive Settings Menu**: Press `S` to toggle a live HUD menu to manage all gesture toggles, skeleton drawing, and visual settings.

---

## 🎮 Controls & Shortcuts Cheat Sheet

| Key / Gesture | Action |
| :--- | :--- |
| **Pinch Finger** (Index + Thumb) | Cycle to the next filter (Gesture) |
| **Bring Hands Close** (Clap) | Cycle to the next filter (Gesture) |
| **`N`** or **`Space`** | Cycle to the next filter (Keyboard) |
| **`S`** | Open / Close the On-Screen Settings & Help Panel |
| **`G`** | Master Toggle: Turn **ALL** Gestures ON or OFF |
| **`P`** | Toggle **Single-Hand Pinch Gesture** ON / OFF |
| **`C`** | Toggle **Two-Hand Clap Gesture** ON / OFF |
| **`L`** | Toggle **Hand Skeleton Landmarks** Drawing ON / OFF |
| **`1`** – **`5`** or **`[`** / **`]`** | Set Gesture Sensitivity (`1-Low`, `2-Med`, `3-High`, `4-V.High`, `5-Ultra`) |
| **`+`** / **`-`** | Enlarge (`+`) or Shrink (`-`) the Filter Size |
| **`F`** | Toggle Full-Screen Camera View |
| **`Q`** or **`ESC`** | Quit Application |

---

## 🛠️ Major Fixes & Enhancements Made

1. **Fixed Legacy MediaPipe Deprecation (`AttributeError: module 'mediapipe' has no attribute 'solutions'`)**:
   - Replaced removed `mp.solutions.hands` with `mp.tasks.vision.HandLandmarker` using `hand_landmarker.task`.
2. **Python 3.13 Windows `ctypes` Compatibility Fix**:
   - Added automatic Windows C-bindings patch for `ctypes.cdll.msvcrt.free` on Python 3.13+.
3. **100% Reliable 2-Hand Sorting**:
   - Replaced unreliable `handedness` classification loops with horizontal X-coordinate sorting, guaranteeing correct `left_hand` and `right_hand` assignment.
4. **OpenCV Full-Screen Attribute Fix**:
   - Fixed `AttributeError: module 'cv2' has no attribute 'WNDPROP_FULLSCREEN'` by using standard `cv2.WND_PROP_FULLSCREEN`.
5. **Interactive UI / HUD**:
   - Added live visual feedback banners (`"GESTURE DETECTED! FILTER CHANGED"`), hand count indicators, size counters, and an interactive settings menu overlay (`S`).

---

## 🚀 Quick Start & Installation

### 1. Clone the repository
```bash
git clone https://github.com/mishu006/Filters.git
cd Filters
```

### 2. Set up a virtual environment (Recommended)
```bash
python -m venv venv
```

Activate it:
- **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source venv/bin/activate
  ```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```powershell
python main.py
```

---

## 📁 Project Structure

```
Filters/
├── main.py                # Main entry point: capture loop, gesture handlers & UI HUD
├── hand_tracking.py       # HandTracker class using MediaPipe Tasks HandLandmarker
├── geometry.py            # AR Portal polygon calculations & gesture detectors
├── filters.py             # Definition of 8 custom OpenCV filters
├── hand_landmarker.task   # MediaPipe HandLandmarker TFLite model file
├── requirements.txt       # Project dependencies (opencv-python, mediapipe, numpy)
└── README.md              # Documentation & credits
```

---

## 🎨 Adding New Filters

To create your own custom filter, add a function in `filters.py` that takes a BGR image crop (`np.ndarray`) and returns a modified crop of the same shape:

```python
def filtro_custom(roi: np.ndarray) -> np.ndarray:
    # Your image processing logic here (e.g. cv2.applyColorMap, blurring, tinting)
    return roi
```

Then append your new filter function to the `FILTROS` list at the bottom of `filters.py`. The application will automatically include it in the gesture rotation cycle!

---

## 💻 Tech Stack

- **Language**: Python 3.10 – 3.13
- **Computer Vision**: OpenCV (`opencv-python`)
- **ML Hand Tracking**: MediaPipe Tasks (`mediapipe>=0.10.20`)
- **Array Math**: NumPy

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

**Original Project by [mishu006](https://github.com/mishu006) — Fixed & Upgraded by [baraamallah](https://github.com/baraamallah)**
