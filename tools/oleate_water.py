"""Find transient water bridges in full DMPC/oleate trajectories.

Use while the sheet has a well-defined midplane. A water bridge is a connected
chain of H2O beads across the sheet in a saved frame. It need not survive to
the next frame or imply net water transfer. All lengths are in r_c.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

if __package__:
    from .vesicle_analysis import circ_mean, frame_box, wrap
else:
    from vesicle_analysis import circ_mean, frame_box, wrap

HYDROPHOBIC = ("Et", "MeAc", "Pr", "Bu", "CisButene", "Me")
GRID = 44


def _spanning(points, height, limit, period=None):
    """Indices of H2O components reaching both sides of the given height limits."""
    if not ((height < -limit).any() and (height > limit).any()):
        return
    i, j = cKDTree(points, boxsize=period).query_pairs(1.0, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(points), len(points)))
    labels = connected_components(graph, directed=False)[1]
    for label in np.intersect1d(labels[height < -limit], labels[height > limit]):
        yield np.flatnonzero(labels == label)


def _centres(pos, box, hyd, water):
    """Yield the fractional xy centre of each verified water bridge."""
    size = box[:2]
    chain = pos[hyd].astype(float)
    z0 = circ_mean(chain[:, 2], box[2])
    chain[:, 2] = wrap(chain[:, 2] - z0, box[2])

    def cells(xy):
        ij = np.floor(xy * (GRID / size)).astype(int) % GRID
        return ij[:, 0] * GRID + ij[:, 1]

    # A periodic ratio of smoothed sums and counts follows sheet undulations.
    cell = cells(chain[:, :2])

    def smooth(weights):
        counts = np.bincount(cell, weights=weights, minlength=GRID * GRID)
        grid = counts.reshape(GRID, GRID).astype(float)
        return gaussian_filter(grid, 2.0 * GRID / size, mode="wrap").ravel()

    count = smooth(None)
    mid = np.divide(smooth(chain[:, 2]), count, out=np.zeros_like(count), where=count > 0)
    dz = wrap(pos[water, 2].astype(float) - z0, box[2])
    # Restrict the large water sample before building any neighbour graph.
    near = np.flatnonzero(np.abs(dz) < 1.9 + np.max(np.abs(mid)))
    xy = pos[water[near], :2].astype(float) % size
    height = dz[near] - mid[cells(xy)]
    core = np.abs(height) < 1.9
    core_xy = xy[core]
    core_height = height[core]
    # Contacts must be evaluated in physical coordinates, not in the flattened sheet.
    points = np.column_stack((core_xy, dz[near[core]]))
    for component in _spanning(points, core_height, 1.3, [*size, 0.0]):
        centre_beads = core_xy[component[np.abs(core_height[component]) < 0.7]]
        if not len(centre_beads):
            continue
        centre = centre_beads[0] + wrap(centre_beads - centre_beads[0], size).mean(axis=0)
        dr = wrap(chain[:, :2] - centre, size)
        local = np.sum(dr * dr, axis=1) < 4.5 ** 2
        if not local.any():
            continue
        h = chain[local, 2].mean()
        slab = np.flatnonzero(np.abs(dz - h) < 4.5)
        dr = wrap(pos[water[slab], :2].astype(float) - centre, size)
        inside = np.sum(dr * dr, axis=1) < 2.0 ** 2
        cylinder = np.column_stack((dr[inside], dz[slab[inside]] - h))
        if next(_spanning(cylinder, cylinder[:, 2], 3.5), None) is not None:
            yield (centre % size) / size


def water_sites(tr, types, last):
    """Map steps in [1000, last] with a water bridge to their fractional xy centres.

    tr is returned by vesicle_analysis.open_traj; types is the fragment name
    for each stored particle, in trajectory order.
    """
    types = np.asarray(types)
    if "ids" in tr and not np.array_equal(tr["ids"], np.arange(len(types))):
        raise ValueError("water bridges require all particles in ID order (--water-stride 1)")
    hyd = np.flatnonzero(np.isin(types, HYDROPHOBIC))
    water = np.flatnonzero(types == "H2O")
    if not len(hyd) or not len(water):
        raise ValueError("expected hydrophobic fragments and H2O beads")
    result = {}
    for f, frame in enumerate(tr["frames"]):
        step = int(frame["step"])
        if step > last:
            break
        if step >= 1000:
            sites = list(_centres(frame["pos"], frame_box(tr, f), hyd, water))
            if sites:
                result[step] = np.asarray(sites)
    return result


def water_series(tr, types, last) -> list[int]:
    """Steps with water bridges, counting each saved frame once."""
    return list(water_sites(tr, types, last))
