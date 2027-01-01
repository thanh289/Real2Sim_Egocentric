"""MoGe-2 depth model and normalized camera calibration."""
import numpy as np


def denormalize_moge_intrinsics(K_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert MoGe-2 normalized `(3, 3)` intrinsics into pixel-space intrinsics `K_px`."""
    K_px = K_norm.astype(np.float64).copy()
    if K_px[0, 0] < 10.0:
        K_px[0, 0] *= float(width)
        K_px[0, 2] *= float(width)
        K_px[1, 1] *= float(height)
        K_px[1, 2] *= float(height)
    return K_px.astype(np.float32)


def load_moge2_model(model_id: str, device: str) -> object:
    import torch
    from moge.model.v2 import MoGeModel  # type: ignore

    candidates = [model_id, "Ruicheng/moge-2-vitl-normal", "microsoft/moge-2-vitl-normal"]
    last_err: Exception | None = None
    for cid in dict.fromkeys(candidates):
        try:
            model = MoGeModel.from_pretrained(cid).to(device).eval()
            if device.startswith("cuda") and torch.cuda.is_available():
                model = model.half()
            return model
        except Exception as exc:  # pragma: no cover
            last_err = exc
    raise RuntimeError(f"Failed to load MoGe-2 from {candidates}: {last_err}")
