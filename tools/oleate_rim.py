"""Composition and orientation at projected openings in DMPC/oleate trajectories."""

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .vesicle_analysis import frame_box, wrap
else:
    from vesicle_analysis import frame_box, wrap


_GRID = (np.indices((110, 110)).reshape(2, -1).T + 0.5) / 110


def _rim(head, tail, box, axis):
    """Find projected heads near open grid points and axes pointing into openings."""
    xy = _GRID * box[:2]
    distance, _ = cKDTree(tail[:, :2], boxsize=box[:2]).query(xy)
    free = xy[distance > 1.2]
    if not len(free):
        return np.zeros(len(head), dtype=bool), np.zeros(len(head), dtype=bool)
    distance, nearest = cKDTree(free, boxsize=box[:2]).query(head[:, :2])
    toward = wrap(free[nearest] - head[:, :2], box[:2])
    inward = np.sum(axis[:, :2] * toward, axis=1) > 0.5 * distance
    return distance < 2.0, inward


def rim_stats(tr, types, first_step):
    """Pool head observations in two inclusive windows relative to the first
    sustained opening in membrane.csv (onset 0..3000, growth 4000..12000).
    Pass an open_traj result and one type name per saved bead. None for
    first_step returns {}. Each window reports the number of available frames.

    Rim heads (HAcN or DMPN) lie within 2 r_c of a point on a periodic 110 x 110
    xy grid farther than 1.2 r_c from every projected hydrophobic bead. This
    finer grid locates edges independently of the coarse hole_fraction metric.
    In both rim and other, divide oleate, lateral or inward by heads after
    pooling. The axis from the molecule's hydrophobic centroid to its head
    is lateral for |cos(theta_z)| < 0.5 and inward for a cosine > 0.5 with
    the xy direction to the nearest open point. With no open points all
    heads count as other and none as inward.
    """
    if first_step is None:
        return {}
    types = np.asarray(types)
    mols = tr["mols"]
    heads = np.flatnonzero(np.isin(types, ("DMPN", "HAcN")))
    heads = heads[np.argsort(mols[heads])]
    tails = np.flatnonzero(np.isin(types, ("Et", "MeAc", "Pr", "CisButene", "Me")))
    tail_mols, owner, counts = np.unique(mols[tails], return_inverse=True, return_counts=True)
    if not len(heads) or not np.array_equal(tail_mols, mols[heads]):
        raise ValueError("expected one DMPN or HAcN per molecule with hydrophobic beads")
    oleate = types[heads] == "HAcN"
    steps = tr["frames"]["step"]
    start = int(first_step)
    result = {}
    for window, lo, hi in (("onset", 0, 3000), ("growth", 4000, 12000)):
        begin, end = np.searchsorted(steps, [start + lo, start + hi + 1])
        totals = {k: dict(heads=0, oleate=0, lateral=0, inward=0) for k in ("rim", "other")}
        for f in range(begin, end):
            box = frame_box(tr, f)
            pos = tr["frames"][f]["pos"]
            head = pos[heads] % box
            tail = pos[tails] % box
            # Unwrap each tail around its own head before averaging.
            delta = wrap(head[owner] - tail, box)
            axis = np.column_stack([np.bincount(owner, weights=d) / counts for d in delta.T])
            length = np.linalg.norm(axis, axis=1)
            lateral = np.abs(axis[:, 2]) < 0.5 * length
            axis /= np.where(length > 0, length, 1)[:, None]
            rim, inward = _rim(head, tail, box, axis)
            for name, mask in (("rim", rim), ("other", ~rim)):
                group = totals[name]
                group["heads"] += int(mask.sum())
                group["oleate"] += int((mask & oleate).sum())
                group["lateral"] += int((mask & lateral).sum())
                group["inward"] += int((mask & inward).sum())
        result[window] = dict(frames=int(end - begin), **totals)
    return result
