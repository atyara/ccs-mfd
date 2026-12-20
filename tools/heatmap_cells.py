import sys, re, json
import numpy as np
from PIL import Image
img, setf = sys.argv[1], sys.argv[2]
FIG = sys.argv[4] if len(sys.argv) > 4 else "3.14"
im = np.asarray(Image.open(img).convert("RGB")).astype(float)
H, W, _ = im.shape
names = "AcNH2 HAc Ph Bu CisButene DMP Et EtOH EtNH2 Guanidine Imidazole Me MeSH MeOH MeAcNH2 MeAc MeNH2 PhOH Pr PrOH Pyrrole Azolid H2O ZnAc TriMeNH2 HAcN DMPN GuanidineP ImidazoleP MeNH2P PhOHN MeSHN AzolidP TriMeNH2P".split()
if FIG == "3.13":
    names = names[:25]
n = len(names)
# grid lines: dark separators; find by column/row darkness profile in the lower-left triangle
x0, x1, y0, y1 = (217.0, 217.0 + 25 * 45.7, 94.0, 94.0 + 25 * 22.1) if FIG == "3.13" else (217.0, 1435.0, 100.0, 877.0)
cw, ch = (x1 - x0) / n, (y1 - y0) / n
def cell(r, c):
    xa, xb = x0 + c * cw, x0 + (c + 1) * cw
    ya, yb = y0 + r * ch, y0 + (r + 1) * ch
    p = im[int(ya + 0.3 * ch):int(yb - 0.3 * ch) + 1, int(xa + 0.3 * cw):int(xb - 0.3 * cw) + 1].reshape(-1, 3)
    return np.median(p, axis=0)
alias = {"MeAcNH2": "MeAcNH", "TriMeNH2": "TriMeN", "TriMeNH2P": "TriMeNP"}
# particle set
temps, a = None, {}
sec = ""
for l in open(setf, encoding="utf-8"):
    l = l.strip()
    if not l or l.startswith("#"): continue
    if l.startswith("["):
        sec = "" if l.startswith("[/") else l[1:-1]; continue
    f = l.split()
    if "interaction" in sec.lower() or "pair" in sec.lower():
        if f[0] == "Pair": temps = [float(x) for x in f[1:]]; continue
        p, q = f[0].split("_") if "_" in f[0] else (f[0], f[1])
        v = [float(x) for x in f[-len(temps):]]
        a[(p, q)] = v; a[(q, p)] = v
print("sections ok, pairs", len(a) // 2, "temps", temps)
rows = []
for r in range(n):
    for c in range(r + 1):
        col = cell(r, c)
        p, q = alias.get(names[r], names[r]), alias.get(names[c], names[c])
        known = a.get((p, q))
        rows.append(dict(r=names[r], c=names[c], rgb=[round(x) for x in col], known=known))
json.dump(dict(temps=temps, cells=rows), open(sys.argv[3], "w"))
# signed saturation: + red side (1 - G/255 with R high), - green side (1 - R/255)
def sat(rgb):
    R, G, B = rgb
    return (1 - G / 255) if R >= G else -(1 - R / 255)
for r in rows[:6] + [x for x in rows if x["r"] == "H2O"][:8]:
    print(r["r"], r["c"], r["rgb"], round(sat(r["rgb"]), 3), r["known"])
