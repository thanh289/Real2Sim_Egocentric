"""One model per subprocess. Optional dependencies never enter the notebook kernel."""
from __future__ import annotations

import argparse
from functools import partial
import gc
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import trimesh

from .io_schema import load_stage_npz
from .semantics import save
from .shape_completion import fit_proposal

REPOS = {
    "triposr": ("TripoSR","107cefdc244c39106fa830359024f6a2f1c78871","stabilityai/TripoSR"),
    "triposg": ("TripoSG","a2fce33522cebc080247ad35ab811aeeedc19581","VAST-AI/TripoSG"),
}


def marching_cubes(volume, level):
    """TripoSR expects torchmcubes XYZ output from a ZYX array."""
    import torch
    from skimage.measure import marching_cubes as extract
    v,f,_,_ = extract(volume.detach().float().cpu().numpy(),level=level,allow_degenerate=False)
    return torch.from_numpy(v[:,::-1].copy()),torch.from_numpy(f.copy()).long()


def prepare_sr(source, dest):
    """Adapt a private copy of the pinned code. Avoid compiling a CUDA extension."""
    shutil.copytree(source/"tsr",dest/"tsr",dirs_exist_ok=True)
    for path,old,new in [
        ("models/isosurface.py","from torchmcubes import marching_cubes",
         "from real2sim_ego.completion_worker import marching_cubes"),
        ("utils.py","import rembg",""),
        ("utils.py","image = rembg.remove","import rembg\n        image = rembg.remove"),
    ]:
        p = dest/"tsr"/path
        code = p.read_text(encoding="utf8")
        if code.count(old)!=1:
            raise ValueError("Unexpected TripoSR source: "+path)
        p.write_text(code.replace(old,new),encoding="utf8")


def setup(model,root):
    name,rev,_ = REPOS[model]
    src = root/name
    if not (src/".git").exists():
        src.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","init","-q",str(src)],check=True)
    current = subprocess.run(["git","-C",str(src),"rev-parse","--verify","HEAD"],
                             capture_output=True,text=True)
    if current.stdout.strip()!=rev:
        subprocess.run(["git","-C",str(src),"fetch","--depth=1",
                        f"https://github.com/VAST-AI-Research/{name}.git",rev],check=True)
        subprocess.run(["git","-C",str(src),"checkout","--detach",rev],check=True)
    if model=="triposr":
        prepare_sr(src,root/"sr_cpu_mc")
        src = root/"sr_cpu_mc"
    sys.path.insert(0,str(src))


def _load(model, steps, seed):
    import torch
    from huggingface_hub import snapshot_download
    repo = REPOS[model][2]
    if model=="triposr":
        from tsr.system import TSR
        path = snapshot_download(repo,allow_patterns=["model.ckpt","config.yaml"])
        net = TSR.from_pretrained(path,config_name="config.yaml",weight_name="model.ckpt")
        net.eval().to("cuda")
        def predict(image,low):
            net.renderer.set_chunk_size(2048 if low else 4096)
            code = net([image],device="cuda")
            return net.extract_mesh(code,has_vertex_color=False,resolution=128 if low else 192)[0]
    else:
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline
        path = snapshot_download(repo,ignore_patterns=["*.jpg","*.png","*.gif","*.md"])
        pipe = TripoSGPipeline.from_pretrained(path,torch_dtype=torch.float16).to("cuda",torch.float16)
        pipe.set_progress_bar_config(disable=True)
        # Upstream defaults to 50k samples per decoder call. Reduce attention memory on T4.
        decode = pipe.vae.decode
        def predict(image,low):
            pipe.vae.decode = partial(decode,num_chunks=4096 if low else 8192)
            output = pipe(image=image,generator=torch.Generator(device="cuda").manual_seed(seed),
                          num_inference_steps=steps,guidance_scale=7.,
                          dense_octree_depth=6 if low else 7,hierarchical_octree_depth=7 if low else 8,
                          use_flash_decoder=False)
            v,f = output.samples[0]
            return trimesh.Trimesh(v,f,process=False)
    return predict,Path(path).name


def _memory(torch):
    free,total = torch.cuda.mem_get_info()
    return dict(free_mib=free//2**20,total_mib=total//2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20)


def _generate(folder,model,predict,torch):
    rgba = Image.open(folder/"crop.png").convert("RGBA")
    bg = 128 if model=="triposr" else 255
    image = Image.new("RGB",rgba.size,(bg,)*3)
    image.paste(rgba,mask=rgba.getchannel("A"))
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for low in (False,True):
        try:
            with torch.inference_mode():
                mesh = predict(image,low)
                torch.cuda.synchronize()
            break
        except torch.cuda.OutOfMemoryError:
            if low:
                raise
        # Exit the except scope before collection so tracebacks release tensors.
        gc.collect()
        torch.cuda.empty_cache()
    info = dict(seconds=round(time.monotonic()-start,3),oom_retry=low,**_memory(torch))
    info["resolution"] = (128 if low else 192) if model=="triposr" else (128 if low else 256)
    measurements,_ = load_stage_npz(folder/"observations.npz")
    metrics,observed = fit_proposal(mesh,measurements)
    np.save(folder/(model+"_near_observation.npy"),observed)
    mesh.export(folder/(model+".ply"))
    return dict(info,status="PROPOSAL",**metrics)


def run(work,root,model,steps=30,seed=42):
    log = work/(model+".json")
    record = dict(status="STARTING",model=model,revision=REPOS[model][1],seed=seed,
                  steps=steps if model=="triposg" else None)
    save(log,record)
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Select a Kaggle GPU accelerator")
        torch.cuda.set_device(0)
        torch.manual_seed(seed)
        np.random.seed(seed)
        record.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__),
                      before=_memory(torch),status="SETUP")
        save(log,record)
        setup(model,root)
        record["packages"] = {k:importlib.metadata.version(k) for k in
                              ["transformers","diffusers","huggingface-hub","scikit-image"]}
        record.update(status="LOADING")
        save(log,record)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        predict,revision = _load(model,steps,seed)
        torch.cuda.synchronize()
        record.update(weights_revision=revision,load_and_download_s=round(time.monotonic()-start,3),
                      load_memory=_memory(torch),status="RUNNING",success=0,failed=0)
        save(log,record)
        for name in json.loads((work/"jobs.json").read_text(encoding="utf8")):
            if Path(name).name!=name:
                raise ValueError("Invalid job path")
            folder = work/name
            try:
                stats = _generate(folder,model,predict,torch)
                stats["cold_start"] = record["success"]==0
                record["success"] += 1
            except Exception as exc:
                stats = dict(status="OOM" if isinstance(exc,torch.cuda.OutOfMemoryError) else "ERROR",
                             error=f"{type(exc).__name__}: {exc}"[:600],**_memory(torch))
                record["failed"] += 1
            save(folder/(model+".json"),stats)
            save(log,record)
            print(name,model,stats["status"],stats.get("error",stats.get("seconds")),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        record["status"] = ("OK" if not record["failed"] else "PARTIAL" if record["success"] else "FAILED")
    except Exception as exc:
        record.update(phase=record["status"],status="FAILED",error=f"{type(exc).__name__}: {exc}"[:650])
        if record["phase"]=="LOADING":
            record["load_memory"] = _memory(torch)
        save(log,record)
        raise
    save(log,record)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("model",choices=list(REPOS))
    cli.add_argument("--steps",type=int,default=30)
    cli.add_argument("--seed",type=int,default=42)
    run(**vars(cli.parse_args()))
