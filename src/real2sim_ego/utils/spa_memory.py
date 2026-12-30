"""Memory profiles for the offline SpaTracker predictor, preserving the NB2 pixel frame."""
import gc
import numpy as np


def resize_rgbd(frames, seeds, rgbd, limit):
    import cv2
    depth, intrinsics, poses, valid = rgbd
    h,w = frames.shape[1:3]
    scale = min(1.,limit/max(h,w))
    width,height = max(1,round(w*scale)),max(1,round(h*scale))
    ratio = np.array([width/w,height/h],np.float32)
    offset = .5*(ratio-1.)
    if scale<1.:
        def resize(x,method):
            return np.stack([cv2.resize(frame,(width,height),interpolation=method) for frame in x])
        frames = resize(frames,cv2.INTER_AREA)
        depth = resize(depth.astype(np.float32,copy=False),cv2.INTER_NEAREST_EXACT)
        valid = resize(valid.astype(np.uint8),cv2.INTER_NEAREST_EXACT).astype(bool)
    transform = np.eye(3,dtype=np.float32)
    transform[:2,:2] = np.diag(ratio)
    transform[:2,2] = offset
    return frames, seeds*ratio+offset, (depth,transform@intrinsics,poses,valid),ratio,offset


def run_profiles(run, frames, seeds, objects, hands, model_id, device, rgbd, diagnostics):
    import torch
    # Smaller inputs alone do not limit the encoder or temporal feature maps.
    profiles = [(640,128,392,None,True),(512,96,336,24,True),
                (384,64,280,16,True),(384,64,280,16,False)]
    log = diagnostics["spa_attempts"] = []
    gpu = str(device).startswith("cuda") and torch.cuda.is_available()
    for limit,n,resolution,window,amp in profiles:
        ids = np.linspace(0,len(seeds)-1,min(n,len(seeds)),dtype=int)
        attempt = dict(long_side=limit,queries=len(ids),resolution=resolution,
                       window=window,amp=amp,device=str(device))
        log.append(attempt)
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        try:
            result = run(frames,seeds[ids],objects,hands,model_id,device,rgbd,attempt)
            attempt["status"] = "ok"
            return result
        except (ImportError,ModuleNotFoundError):
            attempt["status"] = "missing_dependency"
            raise
        except (RuntimeError,ValueError,AssertionError) as exc:
            attempt["status"] = "oom" if isinstance(exc,torch.cuda.OutOfMemoryError) else "failed"
            attempt["reason"] = str(exc)[:180]
        except Exception as exc:
            attempt.update(status="error",reason=f"{type(exc).__name__}: {exc}"[:300])
            raise
        finally:
            if gpu:
                attempt["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20)
                attempt["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device)/2**20)
            print("[SpaTrackerV2]",attempt,flush=True)
        # Exit the except block first so the failed predictor and traceback are gone.
        gc.collect()
        if gpu:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    raise RuntimeError("All memory profiles failed: "+log[-1]["reason"])
