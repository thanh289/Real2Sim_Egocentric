"""Compatibility for the optional SpaTrackerV2 visualization import."""


def write_video(filename, video_array, fps, video_codec="libx264", options=None,
                audio_array=None, audio_fps=None, audio_codec=None, audio_options=None):
    """RGB THWC writer for SpaTracker previews on torchvision without video I/O."""
    import imageio.v2 as imageio
    import numpy as np
    if audio_array is not None:
        raise NotImplementedError("SpaTracker preview fallback supports silent RGB only")
    if hasattr(video_array,"detach"):
        video_array = video_array.detach().cpu().numpy()
    frames = np.asarray(video_array,dtype=np.uint8)
    if frames.ndim!=4 or frames.shape[-1]!=3:
        raise ValueError("Expected RGB frames in THWC order")
    params = [arg for k,v in (options or {}).items() for arg in ("-"+str(k),str(v))]
    with imageio.get_writer(str(filename),format="FFMPEG",fps=float(fps),codec=video_codec,
                            output_params=params,macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def load_predictor():
    # Keep the dependency optional and never override a native implementation.
    try:
        import torchvision.io as tvio
    except ModuleNotFoundError as exc:
        if exc.name != "torchvision":
            raise
        tvio = None
    if tvio is not None and not hasattr(tvio,"write_video"):
        tvio.write_video = write_video
    from models.SpaTrackV2.models.predictor import Predictor
    from .spa_ba import install
    install()
    return Predictor
