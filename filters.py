import cv2
import numpy as np


def filtro_1(roi: np.ndarray, **kwargs) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    out = np.zeros_like(roi)
    out[gray < 60] = (15, 8, 10)
    out[(gray >= 60) & (gray < 130)] = (118, 30, 214)
    out[(gray >= 130) & (gray < 195)] = (35, 140, 235)
    out[gray >= 195] = (235, 240, 240)
    return out


def filtro_2(roi: np.ndarray, **kwargs) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cell = int(12 * kwargs.get("intensity", 0.5))
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (xx % cell) - cell / 2
    cy = (yy % cell) - cell / 2
    dist_center = np.sqrt(cx ** 2 + cy ** 2)
    radius = (1 - gray / 255.0) * (cell / 1.4)
    dot_mask = dist_center < radius
    out = np.full_like(roi, 245)
    out[dot_mask] = (15, 15, 15)
    return out


def filtro_3(roi: np.ndarray, **kwargs) -> np.ndarray:
    shift = int(20 * kwargs.get("intensity", 0.5))
    b, g, r = cv2.split(roi)
    r_shift = np.roll(r, -shift, axis=1)
    b_shift = np.roll(b, shift, axis=1)
    out = cv2.merge([b_shift, g, r_shift])
    out[::3, :, :] = (out[::3, :, :] * 0.72).astype(np.uint8)
    return out


def filtro_5(roi: np.ndarray, **kwargs) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def filtro_6(roi: np.ndarray, **kwargs) -> np.ndarray:
    h, w = roi.shape[:2]
    sepia_kernel = np.array(
        [
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189],
        ]
    )
    sepia = cv2.transform(roi, sepia_kernel)
    sepia = np.clip(sepia, 0, 255).astype(np.uint8)

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cy, cx = h / 2, w / 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2) or 1.0
    vignette = np.clip(1 - 0.5 * (dist / max_dist), 0, 1)[..., None]

    out = (sepia * vignette).astype(np.uint8)
    noise = np.random.randint(0, max(1, int(100 * kwargs.get("intensity", 0.5))), out.shape, dtype=np.uint8)
    out = cv2.add(out, noise)
    return out


def filtro_blanco(roi: np.ndarray, **kwargs) -> np.ndarray:
    gb_ind = int(5 * ((10 * kwargs.get("intensity", 0.5))*2 + 1))
    blurred = cv2.GaussianBlur(roi, (gb_ind, gb_ind), 0)
    white = np.full_like(roi, 255)
    out = cv2.addWeighted(blurred, 0.55, white, 0.45, 0)
    return out


def filtro_rosa(roi: np.ndarray, **kwargs) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cell = int(max(1, 10*kwargs.get("intensity", 0.5)))
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cx = (xx % cell) - cell / 2
    cy = (yy % cell) - cell / 2
    dist_center = np.sqrt(cx ** 2 + cy ** 2)
    radius = (1 - gray / 255.0) * (cell / 1.3)
    dot_mask = dist_center < radius

    out = np.full_like(roi, (215, 190, 245))
    out[dot_mask] = (55, 20, 130)
    return out


def filtro_grid(roi: np.ndarray, **kwargs) -> np.ndarray:
    out = roi.copy()
    h, w = out.shape[:2]
    step = int(max(1, 40*kwargs.get("intensity", 0.5)))
    color = (235, 235, 235)

    overlay = out.copy()
    for x in range(0, w, step):
        cv2.line(overlay, (x, 0), (x, h), color, 1)
    for y in range(0, h, step):
        cv2.line(overlay, (0, y), (w, y), color, 1)

    out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)
    return out


def filtro_edges(roi, **kwargs):
    # Edge detection filter
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 10, 300*(1-kwargs.get('intensity', 0.5)))
    # Convert single-channel edges back to 3-channel BGR
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def filtro_portal_masked(roi, **kwargs):
    h, w = roi.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([kwargs.get('p1'), kwargs.get('p2'), kwargs.get('p3'), kwargs.get('p4')], dtype=np.int32)

    # Draw solid white quad inside the portal boundary
    cv2.fillConvexPoly(mask, pts, 255)

    # Generate effect (e.g., thermal/HSV color shift)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = ((hsv[:, :, 0] + 90) % 180)*2*kwargs.get('intensity', 0.5)  # Shift hue
    effect = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Blend original ROI and effect using mask
    output = np.where(mask[:, :, None] == 255, effect, roi)
    return output

def filtro_pixelate(roi, **kwargs):
    pixel_size = int(max(1, 30*kwargs.get('intensity', 0.5)))
    h, w = roi.shape[:2]
    if h == 0 or w == 0:
        return roi

    # Downscale and upscale to create pixelated effect
    small = cv2.resize(roi, (max(1, w // pixel_size), max(1, h // pixel_size)), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return pixelated




FILTROS = [
    # (filter, intensity_required)
    (filtro_grid, True),
    (filtro_1, False),
    (filtro_2, True),
    (filtro_3, True),
    (filtro_5, False),
    (filtro_6, True),
    (filtro_blanco, True),
    (filtro_rosa, True),

    (filtro_edges, True),
    (filtro_portal_masked, True),
    (filtro_pixelate, True)
]