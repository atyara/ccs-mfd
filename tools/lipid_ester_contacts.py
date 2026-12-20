# Share of the bonded neighbours in the repulsion between head beads and ester beads of DMPC,
# from the last configuration of a run (final.bin). Lipid: TriMeNP, DMPN, MeAc, 6 Et, MeAc, 6 Et;
# DMPN is bonded to TriMeNP and to both MeAc.
import json, struct, sys
import numpy as np
for run, a_p, a_n in ((sys.argv[1], float(sys.argv[2]), float(sys.argv[3])),):
    raw = open(run + "/final.bin", "rb").read()
    assert raw[:8] == b"MFDFIN01"
    n, = struct.unpack_from("<I", raw, 8)
    box = np.array(struct.unpack_from("<3f", raw, 20), dtype=np.float64)
    types = np.frombuffer(raw, dtype=np.uint8, count=n, offset=32)
    pos = np.frombuffer(raw, dtype="<f4", count=3 * n, offset=32 + 2 * n).reshape(n, 3).astype(np.float64)
    names = json.load(open(run + "/meta.json"))["types"]
    T = {s: k for k, s in enumerate(names)}
    first = np.flatnonzero(types == T["TriMeNH2P"])
    pattern = [T["TriMeNH2P"], T["DMPN"], T["MeAc"]] + [T["Et"]] * 6 + [T["MeAc"]] + [T["Et"]] * 6
    for k, t in enumerate(pattern):
        assert np.all(types[first + k] == t), "unexpected bead order"
    nl = len(first)
    N, P, E1, E2 = pos[first], pos[first + 1], pos[first + 2], pos[first + 9]
    E = np.concatenate([E1, E2]); owner = np.concatenate([np.arange(nl), np.arange(nl)])
    def dist(A, B):
        d = A[:, None, :] - B[None, :, :]
        d -= box * np.round(d / box)
        return np.sqrt((d ** 2).sum(-1))
    print("%s: %d lipids, box %.2f x %.2f x %.2f r_c" % (run.split("/")[-1], nl, *box))
    for label, A, a in (("DMPN - MeAc", P, a_p), ("TriMeNP - MeAc", N, a_n)):
        r = dist(A, E)
        same = (np.arange(nl)[:, None] == owner[None, :])
        w = np.clip(1.0 - r, 0.0, None)            # force a w, energy a w^2 / 2, virial a w r
        inside = r < 1.0
        rs = r[same]
        tot_f, own_f = (w * r).sum(), (w * r)[same].sum()
        tot_e, own_e = (w ** 2).sum(), (w ** 2)[same].sum()
        print("  %-15s a = %.1f: own lipid: mean distance %.3f r_c, %4.1f %% closer than r_c; pairs within r_c per head bead: own %.2f, other lipids %.2f" % (
            label, a, rs.mean(), 100.0 * (rs < 1.0).mean(), (inside & same).sum() / nl, (inside & ~same).sum() / nl))
        print("  %-15s share of the own lipid: %4.1f %% of the virial, %4.1f %% of the energy; energy per lipid %.2f kT* units (own %.2f)" % (
            "", 100.0 * own_f / tot_f, 100.0 * own_e / tot_e, 0.5 * a * tot_e / nl, 0.5 * a * own_e / nl))
