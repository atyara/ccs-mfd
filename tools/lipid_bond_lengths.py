# Mean distance of bonded neighbours in DMPC from final.bin, against the bond length the run sets
# (--bonds geom: 1.27 A * (n_i + n_j) / 2 with the path atoms of particle_set.rs).
import json, struct, sys
import numpy as np
PATH = {"TriMeNH2P": 2.0, "DMPN": 5.0, "MeAc": 4.0, "Et": 2.0}
for run in sys.argv[1:]:
    raw = open(run + "/final.bin", "rb").read()
    n, = struct.unpack_from("<I", raw, 8)
    box = np.array(struct.unpack_from("<3f", raw, 20), dtype=np.float64)
    types = np.frombuffer(raw, dtype=np.uint8, count=n, offset=32)
    pos = np.frombuffer(raw, dtype="<f4", count=3 * n, offset=32 + 2 * n).reshape(n, 3).astype(np.float64)
    meta = json.load(open(run + "/meta.json")); names = meta["types"]; rc = meta["rc_angstrom"]
    first = np.flatnonzero(types == names.index("TriMeNH2P"))
    bonds = {"TriMeNP-DMPN": [(0, 1)], "DMPN-MeAc": [(1, 2), (1, 9)], "MeAc-Et": [(2, 3), (9, 10)],
             "Et-Et": [(k, k + 1) for k in range(3, 8)] + [(k, k + 1) for k in range(10, 15)]}
    lab = {"TriMeNP-DMPN": ("TriMeNH2P", "DMPN"), "DMPN-MeAc": ("DMPN", "MeAc"), "MeAc-Et": ("MeAc", "Et"), "Et-Et": ("Et", "Et")}
    print("%s (r_c = %.2f A)" % (run.split("/")[-1], rc))
    for name, prs in bonds.items():
        d = []
        for i, j in prs:
            v = pos[first + i] - pos[first + j]
            v -= box * np.round(v / box)
            d.append(np.sqrt((v ** 2).sum(-1)))
        d = np.concatenate(d)
        r0 = 1.27 * (PATH[lab[name][0]] + PATH[lab[name][1]]) / 2
        print("  %-13s set %.2f A, mean %.2f A (%.2f r_c), %4.1f %% beyond r_c" % (name, r0, d.mean() * rc, d.mean(), 100 * (d > 1).mean()))
