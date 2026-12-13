"""Smoke test for the Real Magic RPG literary illustration asset pipeline.

Only a generic, public-safe art prompt is used. This is not a finished book asset.
"""
import json
import time
from pathlib import Path

import huggingface_hub
import openvino_genai
from PIL import Image

MODEL = "OpenVINO/stable-diffusion-v1-5-int8-ov"
PROMPT = ("medieval manuscript book illustration, detailed black ink woodcut engraving "
          "of a small medieval stone bridge above a river, aged pale parchment, "
          "fine cross hatching and stippling, centered composition, generous blank margins, "
          "monochrome ink, no letters, no typography")
out = Path("art-smoke-output")
out.mkdir(exist_ok=True)
start = time.monotonic()
path = huggingface_hub.snapshot_download(MODEL, local_dir="model", allow_patterns=[
    "*.xml", "*.bin", "*.json", "*.txt", "*.model"
])
download_seconds = time.monotonic() - start
start = time.monotonic()
pipe = openvino_genai.Text2ImagePipeline(path, "CPU")
load_seconds = time.monotonic() - start
start = time.monotonic()
tensor = pipe.generate(PROMPT, width=512, height=512, num_inference_steps=16, guidance_scale=7.0)
generation_seconds = time.monotonic() - start
image = Image.fromarray(tensor.data[0]).convert("RGB")
assert image.size == (512, 512)
image.save(out / "candidate.png", optimize=True)
with Image.open(out / "candidate.png") as saved:
    saved.verify()
report = dict(model=MODEL, prompt=PROMPT, width=512, height=512,
              download_seconds=round(download_seconds, 2),
              load_seconds=round(load_seconds, 2),
              generation_seconds=round(generation_seconds, 2),
              png_bytes=(out / "candidate.png").stat().st_size,
              status="candidate_pending_visual_review")
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
