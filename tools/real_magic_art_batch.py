"""Reusable book-art generation worker; one model load per shard."""
import argparse, hashlib, json, time, re, subprocess, os
from pathlib import Path
from PIL import Image, ImageStat, ImageOps

STYLE="secular historical woodcut illustration, black ink linework, crosshatching, plain aged paper background, single clear subject, picture only"
def entries(path):
    data=json.loads(Path(path).read_text())
    assert isinstance(data,list) and data
    ids=set()
    for row in data:
        assert re.fullmatch(r"[a-z0-9_]+/[0-9]{2}",row["id"])
        assert row["id"] not in ids and row["scene"].strip()
        ids.add(row["id"])
    return data
def generate(a):
    import openvino_genai
    from huggingface_hub import snapshot_download
    tasks=entries(a.manifest)[a.shard::a.shards]
    def valid(row):
        p=Path("candidates")/row["id"]
        try:
            png=p.with_suffix(".png")
            m=json.loads(p.with_suffix(".json").read_text())
            return m["scene"]==row["scene"] and m["sha256"]==hashlib.sha256(png.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError): return False
    tasks=[row for row in tasks if not valid(row)]
    if not tasks: return
    path=snapshot_download("OpenVINO/stable-diffusion-v1-5-int8-ov",local_dir="model",allow_patterns=["*.xml","*.bin","*.json","*.txt","*.model"])
    pipe=openvino_genai.Text2ImagePipeline(path,"CPU")
    for row in tasks:
        out=Path("candidates")/row["id"]
        out.parent.mkdir(parents=True,exist_ok=True)
        png=out.with_suffix(".png")
        prompt=row["scene"]+", "+STYLE
        t=time.monotonic()
        result=pipe.generate(prompt,negative_prompt="cross, crucifix, church, religious icon, lettering, typography, text, manuscript page, watermark, border, collage",width=512,height=512,num_inference_steps=24,guidance_scale=7.0)
        img=Image.fromarray(result.data[0]).convert("RGB")
        # Normalize into approved monochrome ink / aged paper palette.
        img=ImageOps.colorize(img.convert("L"),black="#1d1915",white="#f5e5bd")
        img.save(png,optimize=True)
        out.with_suffix(".json").write_text(json.dumps({"id":row["id"],"scene":row["scene"],"model":"OpenVINO/stable-diffusion-v1-5-int8-ov","seconds":round(time.monotonic()-t,2),"sha256":hashlib.sha256(png.read_bytes()).hexdigest(),"status":"candidate"},indent=2))
        if os.environ.get("ART_CHECKPOINT")=="1":
            subprocess.run(["git","add",str(png),str(out.with_suffix(".json"))],check=True)
            subprocess.run(["git","commit","-m","Art checkpoint "+row["id"]],check=True)
            for attempt in range(20):
                if subprocess.run(["git","pull","--rebase","origin","real-magic-art-pipeline"]).returncode==0 and subprocess.run(["git","push","origin","HEAD:real-magic-art-pipeline"]).returncode==0: break
                time.sleep(3+attempt)
            else: raise RuntimeError("Checkpoint push failed")
def review(a):
    tasks=entries(a.manifest)
    report=[]
    seen=set()
    if a.role!="technical":
        import torch
        from transformers import CLIPModel, CLIPProcessor
        model=CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        processor=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    for row in tasks:
        p=Path("candidates")/row["id"]
        png=p.with_suffix(".png")
        with Image.open(png) as im:
            im.load()
            im=im.convert("RGB")
        meta=json.loads(p.with_suffix(".json").read_text())
        digest=hashlib.sha256(png.read_bytes()).hexdigest()
        if a.role=="technical":
            score=float(im.size==(512,512) and digest==meta["sha256"] and digest not in seen and ImageStat.Stat(im.convert("L")).stddev[0]>8)
            seen.add(digest)
        else:
            labels=[row["scene"],"a religious cross or crucifix on parchment","a page filled with handwritten letters","a generic medieval scholar without the requested object","an unrelated medieval landscape"] if a.role=="editorial" else ["secular black ink woodcut illustration on plain aged paper","religious manuscript with crosses","page of handwritten text","modern color photograph","bright cartoon illustration"]
            with torch.inference_mode():
                result=model(**processor(text=labels,images=im,return_tensors="pt",padding=True))
                score=float(result.logits_per_image.softmax(dim=1)[0,0])
        report.append({"id":row["id"],"role":a.role,"score":round(score,4),"precheck_pass":score>=(1 if a.role=="technical" else .65),"requires_final_review":True,"score_kind":"relative_softmax_not_probability_of_correctness"})
    out=Path("review");out.mkdir(exist_ok=True)
    (out/f"{a.role}.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=12)
    p.add_argument("--role",choices=["technical","editorial","artistic"])
    a=p.parse_args()
    assert 1<=a.shards<=12 and 0<=a.shard<a.shards
    if a.role:review(a)
    else:generate(a)
