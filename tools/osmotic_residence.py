"""Check individual bilayer assignments in the long DMPC run at 13 waters per lipid.

Run python tools/osmotic_residence.py from the project root. Reads the trajectory
and checks every total against osmotic.csv. Prints results without changing files.
"""
import json
import os
from pathlib import Path

import numpy as np

from osmotic_analysis import CHAIN
from vesicle_analysis import circ_mean, frame_box, open_traj


SOURCE = Path("runs/q/q_c08_w13_x43_s2")


def assignments(tr, names):
    """Track the original molecule IDs, using the midplanes of osmotic_analysis."""
    chain = np.isin(np.asarray(names)[tr["types"]], CHAIN)
    ids, index, weights = np.unique(tr["mols"][chain], return_inverse=True, return_counts=True)
    if len(ids) != 1000:
        raise ValueError("expected two bilayers of 500 lipids")
    first = index < 500
    states = np.empty((tr["nf"], len(ids)), dtype=bool)
    for i, frame in enumerate(tr["frames"]):
        length = frame_box(tr, i)[2]
        z = frame["pos"][chain, 2].astype(float)
        z1 = circ_mean(z[first], length)
        gap = (circ_mean(z[~first], length) - z1) % length
        # Unwrap through the gap, placing the periodic cut in the outer water.
        height = (z - z1) % length
        height[height > (length + gap) / 2] -= length
        centroid = np.bincount(index, weights=height) / weights
        states[i] = centroid > gap / 2
    return ids, states


def both_sides(states, hold):
    """One uninterrupted block of at least hold samples on each side, in either order."""
    if hold < 1:
        raise ValueError("hold must be positive")
    sums = np.vstack((np.zeros(states.shape[1], dtype=int), states.cumsum(axis=0)))
    windows = sums[hold:] - sums[:-hold]
    return np.any(windows == 0, axis=0) & np.any(windows == hold, axis=0)


def main():
    tr = open_traj(SOURCE / "traj.bin")
    steps = tr["frames"]["step"]
    np.testing.assert_array_equal(steps, np.arange(0, 4000001, 2500))
    ids, states = assignments(tr, json.loads((SOURCE / "meta.json").read_text())["types"])
    np.testing.assert_array_equal(states[0], np.arange(len(ids)) >= 500)
    csv = Path(os.environ.get("MFD_Q_ANALYSIS", SOURCE.parent)) / SOURCE.name / "osmotic.csv"
    reference = np.genfromtxt(csv, names=True, delimiter=",")
    mixed = (states != states[0]).sum(axis=1)
    np.testing.assert_array_equal(steps, reference["step"])
    np.testing.assert_array_equal(mixed, reference["mixed"])
    print(f"Matched {len(steps)} stored mixed counts in {csv}")
    for start in (1250000, 1750000):
        take = steps >= start
        print(f"Steps {start} through {steps[-1]}, mixed count {mixed[take].min()} to {mixed[take].max()}")
        for hold in (1, 50, 100):
            selected = ids[both_sides(states[take], hold)]
            unit = "sample" if hold == 1 else "consecutive samples"
            print(f"  {len(selected)} lipids with at least {hold} {unit} per side")
            if hold == 100:
                print("  Molecule IDs", *selected)


if __name__ == "__main__":
    main()
