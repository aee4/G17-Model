import os

# App-level tests exercise the first-stage pipeline offline; the crop-and-refine stage has its own
# tests (tests/test_refine.py) and would otherwise try to download its weights from Hugging Face.
os.environ.setdefault("G17_REFINE", "0")
