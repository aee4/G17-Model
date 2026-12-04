# G17 AMFU-Net Streamlit Demo

A warm-graphite "reading room" workspace built with native Streamlit controls: the scan is the hero, controls stay ivory and amber is reserved for the model's outline and Check flags. Text uses the bundled Atkinson Hyperlegible Next typeface (SIL OFL, `static/`). Add
de-identified breast ultrasound scans, run analysis, then inspect large original
and overlay comparisons, enhanced scans, probability maps and binary masks.
Numbered scan selections distinguish duplicate filenames. The threshold beside
the results changes masks from saved probabilities without rerunning either model.

The processing card follows actual checking, optional model loading, enhancement,
batched inference and result preparation. A CSS scan sweep, waveform and
indeterminate bar illustrate activity rather than live predictions. Completed
runs, rejected batches and failures stop the animation and retain an expandable
stage history. Model loading is shown only on an actual cache miss, and resource
failures remain retryable. There are no invented percentages or ETAs.

The layout adapts to desktop, tablet and phone screens. Controls remain native
and keyboard accessible; reduced-motion preferences disable custom animation.
Local CSS and bundled SVG assets require no animation service or CDN. See
[third-party notices](THIRD_PARTY_NOTICES.md) for the bundled Lucide icon.
Streamlit usage telemetry is disabled. Do not upload identifiable patient data.

This Streamlit application demonstrates breast-lesion segmentation with the
**G17 small model: one U-Net++ (ImageNet ResNet-34 encoder) distilled from the
earlier 3-member ensemble, followed by a MiT-B2 crop-and-refine stage**. The
network averages the scan and its mirror image. It was trained to copy the
ensemble's output (knowledge distillation, teacher weight 0.9) with Focal
Tversky loss and scanner-appearance augmentation on BUS-BRA, BUSI, BUS-UCLM and
BrEaST. Internal test Dice (266 held-out scans from BUS-BRA, BUSI and BUS-UCLM):
**89.40%** with the refiner, against 89.51% for the previous app (3-member
ensemble + 3 refiners): −0.11, paired bootstrap 95% CI −0.74 to +0.58. That is
not clinical accuracy. Weights are stored in float16: about **102 MB** in total,
down from 634 MB. Input is the grayscale scan resized to 256 × 256; there is no
despeckling or CLAHE step.

The app runs only this model. The previous ensemble (`final/` + `final_refine/`) stays on Hugging Face. The earlier Exp-25 AMFU-Net (82.76% internal
test Dice) is no longer offered in the interface; its loader (`checkpoint_exp25.py`)
and validation notes stay in the repository so a comparison mode can return when
a newer model is ready to test against the current one.

**Crop-and-refine second stage.** After the first stage, the app takes the
largest predicted region, pads its bounding box by 25% per side, crops that box
from the scan at 512 px, and runs a U-Net with a MiT-B2 encoder on the crop (with
mirror TTA). Inside the box the mask is the average of the refiner and the first
stage; outside it is unchanged. It adds well under a second per scan on CPU. The
refiner loads from `final_small_kd_refine/` in the same Hugging Face repository at
a pinned revision (`refine.py`), with SHA-256 checks; set `G17_REFINE=0` to switch
the stage off, or `G17_REFINE_DIR` to load it from a local folder. The **Check**
flag is computed on the first stage.

Each scan also gets quality signals (agreement, uncertain-boundary ratio, number
of regions). With one network there is no ensemble to compare, so **agreement**
compares the outline drawn for the scan with the one drawn for its mirror image
(`agreement_views: "flip"` in `config.json`). A **Check** flag marks scans with
low agreement or an empty mask; the threshold is calibrated on the held-out test
set and shipped with the weights (`review_rule`): with agreement below 95.14% it flagged 12.0% of the 266 test scans and caught 6 of 8 failed outlines (Dice < 50%); flagged scans averaged 73.2% Dice against 91.6% for the rest (the old 3-model rule: 12%, 7 of 8). It highlights
likely weak segmentations but will miss some and flag some good ones, and the
threshold should be confirmed on a fresh cohort.

Weights load from a pinned Hugging Face revision (`checkpoint.py`) with SHA-256
checks and strict key matching, or from a local folder set in `G17_MODEL_DIR`.

Before any segmentation, the app runs the pretrained
[ModalityScan INT8 ONNX model](https://huggingface.co/vectorsense/modalityscan)
locally with ONNX Runtime's `CPUExecutionProvider`. No classifier is trained.
Weights and all four configuration files are pinned to verified commit
`2a85d5aee29ee62bf2795cbd6e02c8ee5c248eb9` and cached together using
`st.cache_resource`; Hugging Face also caches downloads on disk.

The check uses RGB, bilinear aspect-preserving letterboxing to 224 pixels,
black padding, and configured ImageNet normalization. It applies configured
temperature scaling, energy rejection, supported-class filtering and the
modality/group/family abstention cascade. The supplied default `balanced`
policy includes a US override of 0.68; this is separate from the adjustable
segmentation pixel threshold. Only a specific `US` modality result passes.
Groups, families, unsupported classes, abstentions and OOD results cannot pass.
Accepted uploads enter the original SRAD/CLAHE/AMFU-Net pipeline unchanged.

Mixed batches process accepted files and list rejected filenames with reasons.
An entirely rejected batch produces no segmentation. Any input-check loading,
decoding or classification error blocks the entire run, including otherwise
accepted files. New runs and upload changes clear previous results.

This check recognizes ultrasound appearance; it does not establish breast
anatomy, lesion presence or diagnostic suitability. The upstream model card
reports US recall of 95.58% and precision of 86.10% on its evaluation corpus.
These are not accuracy measurements for this app. Open-set rejection is
explicitly unmeasured; unrelated images may pass and ultrasound may be rejected.
Screenshots of ultrasound can also resemble ultrasound. See
[validation notes](VALIDATION.md) for local sample counts and limitations.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and add these files to its root.
2. Go to https://share.streamlit.io and select **Create app**.
3. Choose the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy the app.

The config and `model.safetensors` are downloaded from
`Ahorts/G17-AMFU-Net-Paper`, pinned to revision
`f2f5d8c9d95611360a5a991e74a9e8f2932b97a8`.
Experiment branch: `exp25-unet-dag-gpu-reflect-enhanced-cosine-only`.
This is a Git revision, not a subfolder. The verified config is `AMFUNet`,
base channels 32, image size 256, DAG enabled and MFEF disabled.
MFEF is neither instantiated nor applied for this checkpoint. Architecture
toggles match [Ahortz's training implementation](https://github.com/aee4/AMFU-Net-G17-/blob/main/training/training_marimo.py).
Weights load with `load_state_dict(strict=True)`; missing, unexpected or
shape-mismatched keys fail the run. There is no partial-weight fallback.
Inference preserves SRAD + CLAHE, area resize and `(x / 255 - 0.5) / 0.5`
normalization. Reflection padding was a training augmentation and is not
applied during inference.
The model is cached after loading, so it is not downloaded for every prediction.
Both models are loaded lazily on analysis; the segmentation model is loaded
only when the input check accepts at least one file. Upload pixels are processed
locally by the app; model downloads require network access on the first run.

Research demonstration only. This model assumes a lesion is present and is not
a clinical diagnostic tool.
Do not upload identifiable patient data.

## Checks

```bash
python -m unittest discover -s tests -v
python validate_checkpoint.py SAMPLE_DIRECTORY --output LOCAL_REPORT.json
```

Test configuration fixtures are unmodified Apache-2.0 ModalityScan JSON files
from the pinned revision. They allow policy tests without model downloads.
Runtime dependencies are still required for loader and app integration tests.
The checkpoint smoke test uses the public samples documented in VALIDATION.md;
keep its generated report, masks and overlays outside tracked source files.
