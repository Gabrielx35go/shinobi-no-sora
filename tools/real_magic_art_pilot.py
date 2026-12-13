"""Bounded integration test of generated artwork, sharding and review."""
import argparse, hashlib, json, time
from pathlib import Path
from PIL import Image, ImageStat

SCENES = [
    "a stone bridge over a river",
    "an open medieval book and a quill on a wooden desk",
    "a medieval watermill beside a stream",
    "a mountain path through a pine forest",
    "a medieval herbalist examining a plant",
    "a stone watchtower on a distant hill",
    "a blacksmith's anvil and tools",
    "a sailing boat approaching a medieval harbor",
    "a medieval merchant's weighing scales",
    "a medieval castle courtyard",
    "a candlelit library with shelves of manuscripts",
    "a traveler carrying a satchel on a rural road",
]
def generate(shard):
    import openvino_genai
    from huggingface_hub import snapshot_download
    model = snapshot_download("OpenVINO/stable-diffusion-v1-5-int8-ov",local_dir="model",allow_patterns=["*.xml","*.bin","*.json","*.txt","*.model"])
    pipe = openvino_genai.Text2ImagePipeline(model,"CPU")
    prompt = "Medieval manuscript illustration of " + SCENES[shard] + ", black ink woodcut, pale aged parchment, cross hatching, stippling, generous blank margins, no text"
    t = time.monotonic()
    result = pipe.generate(prompt,width=512,height=512,num_inference_steps=16,guidance_scale=7.0)
    out = Path("candidate")
    out.mkdir(exist_ok=True)
    img = Image.fromarray(result.data[0]).convert("RGB")
    path = out / f"{shard:02}.png"
    img.save(path,optimize=True)
    (out / f"{shard:02}.json").write_text(json.dumps({"id":shard,"prompt":prompt,"seconds":round(time.monotonic()-t,2),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"status":"pending_visual_review"},indent=2))
def review(role):
    files=sorted(Path("candidates").rglob("*.png"))
    assert len(files)==12, f"expected 12 candidates, got {len(files)}"
    reports=[]
    hashes=set()
    for p in files:
        with Image.open(p) as img:
            img.load()
            rgb=img.convert("RGB")
            size=img.size
            deviation=ImageStat.Stat(rgb.convert("L")).stddev[0]
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        meta=json.loads(p.with_suffix(".json").read_text())
        if role=="technical":
            passed=size==(512,512) and digest==meta["sha256"] and digest not in hashes
            hashes.add(digest)
        elif role=="visual_precheck":
            passed=deviation>8
        else:
            passed=SCENES[meta["id"]] in meta["prompt"]
        reports.append({"id":meta["id"],"check_passed":passed,"status":"pending_semantic_and_visual_review","role":role})
    out=Path("review")
    out.mkdir(exist_ok=True)
    (out/f"{role}.json").write_text(json.dumps(reports,indent=2))
    if not all(r["check_passed"] for r in reports):
        raise SystemExit("Precheck failed")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shard",type=int,choices=range(12))
    p.add_argument("--review",choices=["technical","visual_precheck","editorial_precheck"])
    a=p.parse_args()
    if a.review: review(a.review)
    elif a.shard is not None: generate(a.shard)
    else: p.error("choose one operation")
