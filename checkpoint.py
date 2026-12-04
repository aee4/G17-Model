"""Load the G17 first-stage segmentation model with strict, verified weight loading.

Deployed model: one U-Net++ (ResNet-34 encoder) distilled from the previous three-member ensemble (final/), trained on
train + validation + BrEaST, stored in float16 (final_small_kd/). The model is flip-averaged. With a single network there
are no members to compare, so the "agreement" quality signal compares the two flip views instead (config
agreement_views="flip"): member_probabilities then holds the scan's view and the mirrored view.
Weights and config come from a pinned Hugging Face revision, or from a local folder named by the G17_MODEL_DIR
environment variable (same files: config.json + *.safetensors). Multi-member bundles (final/) still load unchanged.
"""
import hashlib
import json
import os
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


MODEL_REPOSITORY = "aee4/G17-BUS-Segmentation"
MODEL_SUBFOLDER = "final_small_kd"   # previous app ensemble: final/ @ 2eafa71e…
MODEL_BRANCH = "main"
MODEL_REVISION = "47acb8c91f554aa695d2dec7838b36b3de1869cf"  # upload commit of final_small_kd/
MODEL_LABEL = "G17 small: distilled U-Net++ (ResNet-34), flip TTA"
LOCAL_DIR_ENV = "G17_MODEL_DIR"

EXPECTED = dict(architectures=["UnetPlusPlus"], encoder_name="resnet34", in_channels=1, classes=1, image_size=256)
RULE_KEYS = {"metric", "direction", "threshold"}
AGREEMENT_VIEWS = ("members", "flip")


class SegmentationEnsemble(torch.nn.Module):
    """forward(pixel_values) -> {"probabilities": (B,1,H,W), "member_probabilities": (B,M,H,W)}."""

    def __init__(self, members, review_rule, info, agreement_views="members"):
        super().__init__()
        if agreement_views not in AGREEMENT_VIEWS:
            raise ValueError(f"agreement_views must be one of {AGREEMENT_VIEWS}")
        self.members = torch.nn.ModuleList(members)
        self.review_rule = review_rule
        self.info = info
        self.agreement_views = agreement_views

    @torch.inference_mode()
    def forward(self, pixel_values):
        probabilities = []
        for member in self.members:
            p = torch.sigmoid(member(pixel_values))
            mirrored = torch.flip(torch.sigmoid(member(torch.flip(pixel_values, [-1]))), [-1])
            if self.agreement_views == "flip":   # keep both views: the agreement signal compares them
                probabilities += [p[:, 0], mirrored[:, 0]]
            else:
                probabilities.append(0.5 * (p + mirrored)[:, 0])
        stacked = torch.stack(probabilities, dim=1)
        # the mean over views equals the mean of the flip-averaged members, so the mask is the same either way
        return {"probabilities": stacked.mean(1, keepdim=True), "member_probabilities": stacked}


def _fetch(name):
    local = os.environ.get(LOCAL_DIR_ENV)
    if local:
        path = Path(local) / name
        if not path.is_file():
            raise FileNotFoundError(f"{name} not found in {LOCAL_DIR_ENV}={local}")
        return str(path)
    return hf_hub_download(MODEL_REPOSITORY, f"{MODEL_SUBFOLDER}/{name}", revision=MODEL_REVISION)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint():
    """Return a CPU eval ensemble only after config, hashes and every weight key check out."""
    with open(_fetch("config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    for key, value in EXPECTED.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected model config {key}: {config.get(key)!r}")
    members = config.get("members")
    rule = config.get("review_rule")
    if not isinstance(members, list) or not members:
        raise ValueError("Model config lists no ensemble members")
    if not isinstance(rule, dict) or set(rule) != RULE_KEYS or rule["direction"] not in ("below", "above"):
        raise ValueError(f"Invalid review rule: {rule!r}")
    views = config.get("agreement_views", "members")
    if views not in AGREEMENT_VIEWS or (views == "members" and len(members) < 2):
        raise ValueError(f"Invalid agreement_views {views!r} for {len(members)} member(s)")

    models = []
    for name in members:
        path = _fetch(name)
        expected_hash = config.get("sha256", {}).get(name)
        if expected_hash is None or _sha256(path) != expected_hash:
            raise RuntimeError(f"Checksum mismatch for {name}")
        model = smp.UnetPlusPlus(encoder_name=config["encoder_name"], encoder_weights=None,
                                 in_channels=config["in_channels"], classes=config["classes"])
        weights = load_file(path, device="cpu")
        expected_keys = set(model.state_dict())
        missing = sorted(expected_keys - weights.keys())
        unexpected = sorted(weights.keys() - expected_keys)
        if missing or unexpected:
            raise RuntimeError(f"{name} key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.load_state_dict(weights, strict=True)   # float16 files are cast into the float32 model here
        models.append(model.eval())
    info = {k: config.get(k) for k in ("internal_test", "review_rule_calibration", "training")}
    return SegmentationEnsemble(models, rule, info, agreement_views=views).eval()
