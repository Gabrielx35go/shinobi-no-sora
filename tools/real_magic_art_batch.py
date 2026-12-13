"""Reusable book-art generation worker; one model load per shard."""
import argparse, hashlib, json, time, re, subprocess, os
from pathlib import Path
from PIL import Image, ImageStat, ImageOps

STYLE="secular historical woodcut illustration, black ink linework, crosshatching, plain aged paper background, single clear subject, picture only"
VERSION="art-v2"
def direction(row):
    scene=row["scene"]
    key=(row["id"]+" "+scene).lower()
    modes=[
      (r"magic|mana|spell|rune|arcane|element|ritual","arcane diagram, elemental energy, geometric sigils"),
      (r"beast|creature|monster|dragon|animal","naturalist specimen plate, distinctive creature anatomy"),
      (r"sword|combat|weapon|blade|martial","dynamic martial illustration, clear body posture"),
      (r"divine|god|temple|relig|sacred|cleric","mythic sacred illustration, symbolic ritual objects"),
      (r"map|travel|explor|route|geograph","explorer field sketch, distinctive landmarks")]
    mode=next((v for k,v in modes if re.search(k,key)),"narrative fantasy engraving, specific foreground action")
    views=["close-up detail","wide environmental view","three-quarter perspective","low angle","overhead view"]
    view=views[int(hashlib.sha256(row["id"].encode()).hexdigest(),16)%len(views)]
    return f"{scene}, {mode}, {view}, fantasy ink engraving on ivory paper"
def fingerprint(im):
    p=list(im.convert("L").resize((9,8),Image.Resampling.LANCZOS).getdata())
    return sum((p[y*9+x]>p[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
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
            return m.get("version")==VERSION and m["scene"]==row["scene"] and m["sha256"]==hashlib.sha256(png.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError): return False
    tasks=[row for row in tasks if not valid(row)]
    if not tasks: return
    path=snapshot_download("OpenVINO/stable-diffusion-v1-5-int8-ov",local_dir="model",allow_patterns=["*.xml","*.bin","*.json","*.txt","*.model"])
    pipe=openvino_genai.Text2ImagePipeline(path,"CPU")
    for row in tasks:
        out=Path("candidates")/row["id"]
        out.parent.mkdir(parents=True,exist_ok=True)
        png=out.with_suffix(".png")
        prompt=direction(row)
        t=time.monotonic()
        for attempt in range(3):
            result=pipe.generate(prompt,negative_prompt="generic medieval landscape, lettering, typography, watermark, collage",width=512,height=512,num_inference_steps=24,guidance_scale=7.0)
            img=Image.fromarray(result.data[0]).convert("RGB")
            fp=fingerprint(img)
            prior=[]
            for f in Path("candidates").rglob("*.json"):
                try:
                    md=json.loads(f.read_text())
                    if md.get("id")!=row["id"] and md.get("version")==VERSION: prior.append(int(md["fingerprint"],16))
                except (OSError,ValueError,KeyError): pass
            if ImageStat.Stat(img.convert("L")).stddev[0]>8 and all((fp^v).bit_count()>8 for v in prior): break
            prompt=direction(row)+", alternate composition "+["close foreground","isolated subject","dramatic perspective"][attempt]
        else:
            print("Rejected after three attempts:",row["id"],flush=True)
            continue
        # Normalize into approved monochrome ink / aged paper palette.
        img=ImageOps.colorize(img.convert("L"),black="#1d1915",white="#f5e5bd")
        img.save(png,optimize=True)
        out.with_suffix(".json").write_text(json.dumps({"id":row["id"],"scene":row["scene"],"model":"OpenVINO/stable-diffusion-v1-5-int8-ov","seconds":round(time.monotonic()-t,2),"sha256":hashlib.sha256(png.read_bytes()).hexdigest(),"status":"candidate","version":VERSION,"prompt":prompt,"fingerprint":format(fp,"016x"),"attempt":attempt+1},indent=2))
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
    fingerprints=[]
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
            fp=fingerprint(im)
            score*=float(all((fp^v).bit_count()>8 for v in fingerprints))
            fingerprints.append(fp)
            seen.add(digest)
        else:
            labels=[row["scene"],"a religious cross or crucifix on parchment","a page filled with handwritten letters","a generic medieval scholar without the requested object","an unrelated medieval landscape"] if a.role=="editorial" else [direction(row),"generic medieval castle or bridge landscape","page of handwritten text","modern color photograph","bright cartoon illustration"]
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
