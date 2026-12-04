"""Crop-and-refine (second stage) for the G17 final ensemble.

The first stage outlines the lesion at 256 x 256. The refiner (U-Net with a MiT-B2 encoder; earlier releases averaged
three) then looks again at a crop around that outline, taken from the scan resized to 512 x 512, and its answer is
averaged with the first stage inside the box.
This mirrors the research code exactly (g17core.refine_multi, mode "avg"):

    stage-1 probability >= 0.5 -> largest connected component -> bounding box padded by 25% per side ->
    crop the 512-px scan at that box (coordinates x2) -> resize to 256 x 256 -> each refiner with flip TTA, mean ->
    resize back into the box -> inside the box: 0.5 * refiners + 0.5 * stage 1; outside: stage 1 unchanged.

Weights and config come from the final_small_kd_refine/ folder (float16) of a pinned Hugging Face revision, or from the folder named by
G17_REFINE_DIR. Set G17_REFINE=0 to switch refinement off.
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.ndimage import label

REFINE_REPOSITORY = "aee4/G17-BUS-Segmentation"
REFINE_SUBFOLDER = "final_small_kd_refine"   # previous: final_refine/ (3 refiners) @ 37888c74…
REFINE_REVISION = "47acb8c91f554aa695d2dec7838b36b3de1869cf"   # upload commit of final_small_kd/ + final_small_kd_refine/
LOCAL_DIR_ENV = "G17_REFINE_DIR"
ENABLE_ENV = "G17_REFINE"
EVAL = 256


def refinement_enabled():
    return os.environ.get(ENABLE_ENV, "1") != "0" and (REFINE_REVISION or os.environ.get(LOCAL_DIR_ENV))


def _fetch(name):
    local = os.environ.get(LOCAL_DIR_ENV)
    if local:
        path = Path(local) / name
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found in {LOCAL_DIR_ENV}={local}")
        return str(path)
    return hf_hub_download(REFINE_REPOSITORY, f"{REFINE_SUBFOLDER}/{name}", revision=REFINE_REVISION)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Refiners(torch.nn.Module):
    def __init__(self, members, config):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.margin = float(config.get("box_margin", 0.25))
        self.weight = float(config.get("refiner_weight", 0.5))
        self.source_px = int(config.get("crop_source_px", 512))


def load_refiners():
    """Return the refiners (CPU, eval) after the config, every checksum and every weight key check out."""
    with open(_fetch("config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    names, archs = config.get("members"), config.get("architectures")
    if not names or not archs or len(names) != len(archs):
        raise ValueError("Refiner config must list members and one architecture per member")
    members = []
    for name, arch in zip(names, archs):
        path = _fetch(name)
        expected = config.get("sha256", {}).get(name)
        if expected is None or _sha256(path) != expected:
            raise RuntimeError(f"Checksum mismatch for {name}")
        decoder, encoder = arch.split(":", 1)
        model = getattr(smp, decoder)(encoder_name=encoder, encoder_weights=None, in_channels=1, classes=1)
        weights = load_file(path, device="cpu")
        missing = sorted(set(model.state_dict()) - weights.keys())
        unexpected = sorted(weights.keys() - set(model.state_dict()))
        if missing or unexpected:
            raise RuntimeError(f"{name} key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.load_state_dict(weights, strict=True)   # float16 files are cast into the float32 model here
        members.append(model.eval())
    return Refiners(members, config).eval()


def _largest_component(mask):
    lab, n = label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    return lab == sizes.argmax()


def _padded_box(mask, margin, size=EVAL, min_size=12):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    y0, y1 = int(np.floor(y0 - margin * h)), int(np.ceil(y1 + margin * h))
    x0, x1 = int(np.floor(x0 - margin * w)), int(np.ceil(x1 + margin * w))
    if y1 - y0 < min_size: c = (y0 + y1) // 2; y0, y1 = c - min_size // 2, c + min_size // 2
    if x1 - x0 < min_size: c = (x0 + x1) // 2; x0, x1 = c - min_size // 2, c + min_size // 2
    return max(0, y0), min(size, y1), max(0, x0), min(size, x1)


@torch.inference_mode()
def refine_probability(original_gray, prob256, refiners):
    """original_gray: uint8 (H, W) scan; prob256: float (256, 256) stage-1 probability. Returns the refined map."""
    box = _padded_box(_largest_component(prob256 >= 0.5), refiners.margin)
    if box is None:
        return prob256
    y0, y1, x0, x1 = box
    k = refiners.source_px // EVAL
    hr = cv2.resize(original_gray, (refiners.source_px, refiners.source_px), interpolation=cv2.INTER_AREA)
    crop = torch.from_numpy(hr[y0 * k:y1 * k, x0 * k:x1 * k].astype(np.float32))[None, None]
    crop = F.interpolate(crop, size=(EVAL, EVAL), mode="bilinear", align_corners=False).clamp(0, 255)
    x = (crop / 255.0 - 0.5) / 0.5
    p = torch.stack([0.5 * (torch.sigmoid(m(x)) + torch.flip(torch.sigmoid(m(torch.flip(x, [-1]))), [-1]))
                     for m in refiners.members]).mean(0)
    p = F.interpolate(p, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0, 0].numpy()
    out = prob256.copy()
    out[y0:y1, x0:x1] = refiners.weight * p + (1 - refiners.weight) * prob256[y0:y1, x0:x1]
    return out
