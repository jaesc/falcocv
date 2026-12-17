import hashlib

import cv2
import numpy as np
import base64


def encode_image(image: np.ndarray, quality: int = 85) -> str:
    _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buffer).decode('utf-8')


def encode_image_png(image: np.ndarray) -> str:
    _, buffer = cv2.imencode('.png', image)
    return base64.b64encode(buffer).decode('utf-8')


_MAX_MASK_PNG_DIM = 2048


def _mask_png_payload(mask, color):
    """Encode a single-channel mask overlay for the web canvas.

    The payload is a tinted RGBA PNG (alpha = mask) plus the original mask
    dimensions.  Large masks are downsampled to keep the JSON payload small.
    """
    if not isinstance(mask, np.ndarray) or mask.size == 0:
        return None
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.ndim != 2:
        return None
    if mask.dtype == np.bool_:
        gray = mask.astype(np.uint8) * 255
    elif mask.dtype != np.uint8:
        if mask.dtype.kind == "f" and float(mask.max()) <= 1.0:
            gray = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
        else:
            gray = np.clip(mask, 0, 255).astype(np.uint8)
    else:
        gray = mask
    width, height = int(gray.shape[1]), int(gray.shape[0])
    longest = max(width, height)
    if longest > _MAX_MASK_PNG_DIM:
        scale = _MAX_MASK_PNG_DIM / longest
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    try:
        vals = [max(0, min(int(v), 255)) for v in list(color)[:3]]
    except (TypeError, ValueError):
        vals = []
    if len(vals) < 3:
        vals = [255, 255, 0]
    bgra = np.empty((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)
    bgra[..., 0] = vals[0]
    bgra[..., 1] = vals[1]
    bgra[..., 2] = vals[2]
    bgra[..., 3] = gray
    ok, buffer = cv2.imencode(".png", np.ascontiguousarray(bgra))
    if not ok:
        return None
    raw = buffer.tobytes()
    return {
        "mask_b64": base64.b64encode(raw).decode("utf-8"),
        "mask_key": hashlib.sha1(raw).hexdigest()[:16],
        "mask_width": width,
        "mask_height": height,
    }


def encode_vision_image(vimg, quality: int = 85) -> dict:
    data = vimg.data if hasattr(vimg, 'data') else vimg
    if data is None:
        return {"data_b64": None, "width": 0, "height": 0, "overlays": []}
    h, w = data.shape[:2]
    b64 = encode_image(data, quality)
    overlays = []
    if hasattr(vimg, 'overlay_layers'):
        for name, layer in vimg.overlay_layers.items():
            if not layer.visible:
                continue
            for elem in layer.elements:
                overlay = elem.to_dict() if hasattr(elem, 'to_dict') else {}
                if isinstance(overlay, dict):
                    payload = overlay.get("data")
                    if isinstance(payload, dict) and "mask" in payload:
                        clean = dict(payload)
                        mask = clean.pop("mask")
                        encoded = _mask_png_payload(
                            mask, payload.get("color", (255, 255, 0))
                        )
                        if encoded is not None:
                            clean.update(encoded)
                        overlay["data"] = clean
                overlays.append(overlay)
    return {
        "data_b64": b64,
        "width": w,
        "height": h,
        "overlays": overlays,
    }
