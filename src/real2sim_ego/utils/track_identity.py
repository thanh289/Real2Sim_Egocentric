"""Conservative, per-instance checks on the RGB-D track before choosing a reference."""
import cv2
import numpy as np


def _appearance(image, mask):
    # Bound the cost independently of image size. Histograms tolerate translation
    # and small exposure changes better than per-pixel comparisons.
    pixels = image[mask]
    pixels = pixels[::max(1, len(pixels)//1024)]
    lab = cv2.cvtColor(pixels[None], cv2.COLOR_RGB2LAB)[0].astype(int)
    bins = (lab[:,0]//32)*256 + (lab[:,1]//16)*16 + lab[:,2]//16
    hist = np.bincount(bins, minlength=2048).reshape(8,16,16).astype(np.float32)
    for axis in range(3):
        pad = [(0,0)]*3
        pad[axis] = (1,1)
        ext = np.pad(hist, pad, mode="edge")
        hist = .5*hist + .25*(ext.take(range(hist.shape[axis]), axis) +
                               ext.take(range(2,hist.shape[axis]+2), axis))
    return hist.ravel()/hist.sum()


def screen_track(frames, track, score, attributes, indices, evidence=None):
    """Split only on concurrent appearance and spatial/size discontinuities.

    An evidence frame refers to an original video index, not a sampled offset.
    Keep the verified interval, or prefer sustained evidence and downgrade
    uncertain identities. Neither the NB2b inventory nor its masks are mutated.
    """
    times = np.flatnonzero(score>0)
    keep = score>0
    report = dict(break_frames=[], excluded_frames=[], ambiguous=False)
    if len(times)<3:
        return keep, report
    hist = np.stack([_appearance(frames[t],track[t]) for t in times])
    cuts = []
    for j, (a,b) in enumerate(zip(times,times[1:]),1):
        # Compare short windows as well as consecutive observations to avoid
        # splitting at a transient flash or from gradual changes of viewpoint.
        diff = .5*np.abs(hist[j]-hist[j-1]).sum()
        if diff < .45:
            continue
        ma, mb = track[a], track[b]
        overlap = np.count_nonzero(ma & mb)/min(np.count_nonzero(ma),np.count_nonzero(mb))
        sa, sb = attributes[[a,b],0]
        ratio = min(sa,sb)/max(sa,sb,1e-8)
        if overlap>.24 and ratio>.54:
            continue
        before = hist[max(0,j-3):j].mean(0)
        after = hist[j:j+3].mean(0)
        if .5*np.abs(before-after).sum() >= .42 or diff > .78:
            cuts.append(j)
    if not cuts:
        return keep, report
    runs = np.split(times,cuts)
    anchor = next((r for r in runs if evidence in indices[r]),None)
    if anchor is None:
        anchor = max(runs,key=lambda r: score[r].sum())
    mask = np.isin(times,anchor)
    # Allow recovery after a transient switch if the appearance returns.
    typical = hist[mask].mean(0)
    for run in runs:
        pick = np.isin(times,run)
        if .5*np.abs(hist[pick].mean(0)-typical).sum() < .23:
            mask |= pick
    keep[times[~mask]] = False
    verified = evidence in indices[anchor]
    report.update(break_frames=indices[times[cuts]].tolist(),
                  excluded_frames=indices[times[~mask]].tolist(),
                  evidence_frame=int(evidence) if verified else None,
                  ambiguous=bool(not verified or len(anchor)<2))
    return keep, report
