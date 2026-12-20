"""Assemble the manuscript, reproducibility checks, compact data and offline viewer.

Run from the root after the final analysis, site export and TeX build.
Never copy binaries, user configuration, scratch files or full trajectories.
"""
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import check_evidence

OUT = Path("paper/MFD-2026-12.zip")
README = """Molecular Fragment Dynamics revisited
Andreas Truszkowski-Graw, December 2026

Open paper/main.pdf for the article or viz_f/index.html for the interactive
results in German. Extract the complete directory first.

Verification and build instructions are in paper/REPRODUCE.md.
Run python tools/check_evidence.py here before changing any files.
SHA256SUMS covers the supplied files apart from the checksum list itself.
The complete trajectory archive is separate. No executables are included.
"""


def selected():
    names = {Path(p) for p in ("Cargo.toml", "Cargo.lock", "paper/main.pdf",
                               "paper/.latexmkrc", "paper/REPRODUCE.md", "paper/references.bib",
                               "viz_f/index.html", "viz_f/bridges.png", "viz_rest/index.html",
                               "thesis2/material.md", "thesis2/messwerte.md", "thesis2/bridge_energy_crops.npz",
                               "thesis2/oleate_composition_crops.npz")}
    for pattern in ("paper/*.tex", "paper/sections/*.tex", "paper/tables/*.tex", "paper/fig/*.pdf",
                    "paper/fig/*.png", "viz_f/local/x[0-6].js", "viz_f/data/*/*.json", "thesis2/*.csv",
                    "thesis2/*.json", "src/**/*.rs", "src/**/*.cu", "tools/*.py", "runs/*.sh",
                    "data/*.txt", "data/*.json", "data/cosmo_pyscf/*.sigma", "models/*.txt",
                    "runs/recheck/q/*/osmotic.csv", "runs/recheck/q/*/osmotic.json", "runs/recheck/q/*/meta.json"):
        files = set(Path(".").glob(pattern))
        if not files:
            raise FileNotFoundError(pattern)
        names.update(files)
    # Records and snapshots needed to rebuild the German results page.
    for f in Path("runs").glob("f[0-7]/**/*"):
        if f.is_file() and f.suffix in (".json",".csv",".txt"):
            names.add(f)
    # Include per-frame data and command manifests for all reported oleate runs.
    long_runs = check_evidence.read(Path("thesis2/oleate_long.json"))["runs"]
    for row in long_runs:
        p = Path(row["folder"])
        names.update(p / name for name in ("membrane.csv", "meta.json", "summary.json"))
        if row["arm"] in ("tension", "fixed"):
            names.add(p.with_suffix(".json"))
    for ratio in (3,5,6):
        for seed in range(4,12):
            p = Path(f"runs/oleate/composition/r{ratio}_s{seed}")
            names.update(p / name for name in ("membrane.csv", "meta.json", "summary.json"))
            names.add(p.with_suffix(".json"))
    trials = check_evidence.table(Path("thesis2/bridge_trials.csv"))
    for r in trials:
        prefix = "before_" if r["before"] == "True" else ""
        p = Path("runs/oleate/branches") / f'{prefix}{r["arm"]}_{r["site"]}_{r["replica"]}'
        names.update(p / name for name in ("manifest.json", "membrane.csv", "meta.json", "metrics.json", "summary.json"))
    for p in sorted(names):
        if not p.is_file() or not p.resolve().is_relative_to(Path.cwd()) or p.is_symlink():
            raise ValueError(f"Missing file or non-local source: {p}")
        yield p


def package():
    check_evidence.main()
    sums = []
    with tempfile.TemporaryDirectory(dir=OUT.parent) as temp:
        path = Path(temp) / OUT.name
        with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
            def add(name, content):
                z.writestr(name, content)
                sums.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            add("README.txt", README.encode("utf-8"))
            for p in selected():
                add(p.as_posix(), p.read_bytes())
            z.writestr("SHA256SUMS", "".join(sums).encode("utf-8"))
        with ZipFile(path) as z:
            bad = z.testzip()
            if bad or len(z.namelist()) != len(set(z.namelist())):
                raise ValueError(f"Bad archive: {bad}")
        path.replace(OUT)
    print(OUT, len(sums)+1, "files", round(OUT.stat().st_size/1e6, 1), "MB")
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
