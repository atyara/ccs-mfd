"""Repulsion parameters a_ij of MFD fragments from COSMO-SAC.

Model: COSMO-SAC 2010 (Hsieh, Sandler, Lin, Fluid Phase Equilib. 297 (2010) 90) with three
sigma profiles per molecule (non-hydrogen-bonding, OH, other hydrogen-bonding). The
constants and the profile file format are those of the NIST reference implementation
(Bell et al., J. Chem. Theory Comput. 16 (2020) 2635, github.com/usnistgov/COSMOSAC).

Profiles: one text file per molecule (first line '# meta: {json}' with area and volume, then
3 x 51 rows 'sigma  p(sigma)*A'). The files in data/cosmo_ud come from the UD database of
that repository (free for non-profit academic use, not to be passed on). A directory written
by tools/orca_profiles.py (own ORCA calculations, files named <fragment>.sigma) works as well.

Mapping to DPD. A DPD bead is a piece of matter with a fixed contact area, the same for every
bead type (all beads have the same size and the same number of neighbours), so it stands for
N_seg COSMO surface segments whose charge distribution is that of the fragment molecule. The
Flory-Huggins parameter of two bead types is then

    chi_ij(T) = N_seg * g_seg^E / (kT * theta_i * theta_j)     at theta_i = theta_j = 1/2,

g_seg^E being the residual (contact) excess free energy per segment of the mixture of the two
segment populations. It is symmetric, needs no molecular size, and the surface the capping
hydrogens add to a fragment molecule drops out to first order. By default donors against
non-hydrogen-bonding fragments use the donor's dilute limit instead of equal surface fractions.
The COSMO-SAC-dsp dispersion constant, when available, is added once per bead pair. The repulsion follows with the
relation of Groot and Warren for a density of 3, chi = 0.286 (a_ij - a_ii) / kT:

    a_ij = a_ii + 3.497 * kT* * chi_ij          (kT* = T / 298 K, the engine's energy unit)

N_seg = s * V_bead / a_eff: s is the molecular surface per real volume of chain matter (COSMO
area of a CH2 group, from hexane minus butane, over its volume in liquid alkanes, 26.98 A^3).

Usage (run with python -I, the profile files are downloaded data):
    python -I tools/cosmo_aij.py check  data/cosmo_ud
    python -I tools/cosmo_aij.py table  data/cosmo_ud data/AA_V01.txt [--bead-volume 68.8]
    python -I tools/cosmo_aij.py write  data/cosmo_ud data/AA_V01.txt data/AA_C01.txt --dsp off --donor-state half [--bead-volume 60]
    python -I tools/cosmo_aij.py ions   data/cosmo_pyscf data/AA_V01.txt [--bead-volume 68.8] [--ion-ion parents|set]
    python -I tools/cosmo_aij.py anchors data/cosmo_pyscf [--bead-volume 68.8]
    python -I tools/cosmo_aij.py partition data/cosmo_pyscf
    python -I tools/cosmo_aij.py write data/cosmo_pyscf data/AA_V01_GlyZ.txt data/AA_C08_v68.8.txt --bead-volume 68.8 --born local --anchor on
    table, ions and write accept --anchor on for water pairs (AA_C08), plus --anchor-alkane on for AA_C09.
    ions and write also take [--ion-state half|dilute] [--born pair|local|off]; write also [--charged pairs|rules]

Historical sets: AA_C03 through AA_C07 predate the permittivity estimates for guanidine
and imidazole. Regenerating them now changes the ion contacts of these two fragments in
AA_C03 (--born pair) or adds two permittivity entries in AA_C04 through AA_C07 (--born local).

Charged fragments. COSMO-SAC is defined for neutral matter only, and a single ion has no
reference state in it (a liquid of like charges). With profiles of the ions themselves (IONS) in
the profile directory, the tool therefore evaluates only neutral cation-anion pairs, taken as
one segment population as is usual for ionic liquids, with the formula of the uncharged pairs:
m_CA(X) for every cation C, anion A and uncharged fragment X. In a regular-solution model of
equal beads the 1:1 pair against X has chi = (chi_CX + chi_AX) / 2 - (chi_CC + chi_AA + 2 chi_CA) / 4,
so
    a_CX + a_AX = 2 m_CA(X) + (a_CC + a_AA + 2 a_CA) / 4 - a_ii.
The ion-ion values on the right are those the engine uses (--ion-ion parents, the default: with
--elec ewald the Coulomb interaction is explicit and the engine takes the ion-ion values from
the uncharged parents; --ion-ion set: 50 / 1 as in the file, for runs without it). The sums are split into one value per ion by a
least-squares fit over all pairs; what COSMO-SAC cannot say, the share of the cations against
that of the anions, is set by convention: equal on average over the ions of the set. Without ion
profiles the charged fragments follow the rules of AA_V01 from their uncharged parents.

Born term (--born pair, the default; "on" means the same). COSMO-SAC counts only contacts of surface segments. The
energy of a charge in a medium of low permittivity is not in it, and not in the engine's Ewald
sum either, which uses the permittivity of water everywhere. Without it ions against unpolar
fragments come out too low (the model itself puts tetramethylammonium from water into ethane at
-1.6 kT per bead), and in a tension-free DMPC bilayer the lipids change the leaflet 25 times as
often as with AA_V01 (2026-12-09, at the right area per lipid). The term is the Born energy of
the ion for the transfer from water into the liquid of the fragment,
    a_iX += 3.497 * kT* * q^2 l_B0 / (2 R_i) * (1 / eps_X - 1 / eps_water(T)),
l_B0 = e^2 / (4 pi eps0 kT), R_i the radius of the sphere with the area of the ion's COSMO
cavity (the surface on which the conductor calculation screens the charge), eps_X measured
(PERMITTIVITY), eps_water as in the engine. A bead carries the whole charge, so the term is not
scaled with the bead volume. The pair potential spreads it over the neighbours within r_c, which
is the first-order form of the Born energy as a sum over the surrounding volume, cut at r_c.
Limits of the term: the contact part of COSMO-SAC already holds a part of this energy (counted
twice here); two bonded opposite charges are treated as two free ions; the values end at the
upper limit of the set for every fragment with a permittivity below about 10.
Test of 2026-12-09 (DMPC, tension-free, bead volume 68.8 A^3, measured area 60.6 A^2): without
the term 59.8 A^2 and 813 leaflet changes in 100000 steps; with it 63.5 and 63.6 A^2 (two
seeds) and no change; with it for all pairs but MeAc-DMPN and MeAc-TriMeNP 59.9 A^2 and 4
changes. The 5 % in area come from the term against the ester bead (methyl acetate, 7.07):
2.2 A^2 from MeAc-TriMeNP, 1.1 to 1.4 A^2 from MeAc-DMPN. It is not the bonded neighbour: 93 % of
the bonded DMPN-MeAc pairs are farther apart than r_c, and they carry a fifth of that repulsion
(tools/lipid_ester_contacts.py); the rest are esters of neighbouring lipids.
Limit of a pair value: the term is right for an ion surrounded by X only. Added up over mixed
neighbours it mixes 1 / eps, but permittivities of mixtures follow the volume average of eps
(water-dioxane 1:1 by weight: about 36 measured, 4 from adding 1 / eps), so at a hydrated
interface the term is too strong by up to eps_water / eps_X. Covering both cases needs the local
permittivity around each ion, a many-body term in the engine.

Born term in the engine (--born local). The set then carries no Born term in its a_ij (the
values of --born off) and two more sections, [Permittivity] (PERMITTIVITY of the uncharged
fragments) and [Born radius] (cavity radius of each ion). The engine (mfd --born local,
src/born.rs) computes the Born energy of every charged bead from the permittivity of the beads
around it (the volume mean in each of two shells, the shells added like layers), and since
2026-12-10 also lets the charged beads interact with the mean of their two effective
permittivities in place of water (--born-pairs off: Born energy only). The engine refuses
--born local for a set without the sections, so the term cannot be counted twice.
Test (DMPC as above, sets AA_C04, measured 60.6 A^2):
  Born energy only (2026-12-09): 64.4 to 64.7 A^2 (two seeds), no leaflet change. The term is
  small at the interface, 1.0 kT per lipid (2.6 kT in the configuration of the run without it,
  tools/born_shells.py), but the membrane gives way to it: the head groups take up water (share
  of water among the contact beads of the choline 0.59 -> 0.76) and the area grows.
  With the pair term (2026-12-10): 62.8 and 62.9 A^2 (two seeds), no leaflet change, 4 % above
  the measured area. The pair term is -0.6 kT per lipid, almost all of it between phosphate and
  choline of the same lipid: a zwitterion in a medium of low permittivity costs less than two
  free ions, so it cancels about 40 % of the Born energy.
  Cost: 17 to 21 % of the speed of the DMPC run (Born energy alone 12 to 14 %).
"""
import json
import math
import os
import re
import sys

import numpy as np

# --- COSMO-SAC 2010 constants (NIST reference implementation, struct COSMO3Constants) ---
AEFF = 7.25            # A^2, area of a surface segment
C_OH_OH = 4013.78      # kcal A^4 / (mol e^2)
C_OT_OT = 932.31
C_OH_OT = 3016.43
A_ES = 6525.69         # kcal A^4 / (mol e^2)
B_ES = 1.4859e8        # kcal A^4 K^2 / (mol e^2)
R_KCAL = 1.38064903e-23 * 6.022140758e23 / 4184.0
Q0, R0, Z_COORD = 79.53, 66.69, 10.0   # Staverman-Guggenheim combinatorial term
SIGMA = np.linspace(-0.025, 0.025, 51)

# --- mapping to DPD ---
A_II = 23.03                # diagonal of the MFsim particle sets
GROOT_WARREN = 1.0 / 0.286  # (a_ij - a_ii) / (kT chi) at a density of 3
T_REF = 298.0               # K, kT* = T / T_REF
V_CH2 = 26.98               # A^3 per CH2 in liquid n-alkanes at 298 K (hexane 0.6548, hexadecane 0.7701 g/cm^3)
A_REF = 22.4119             # reference value of the charged-fragment rule of AA_V01
CHARGED_MIN, CHARGED_MAX = 4.6729, 46.3271   # limits AA_V01 keeps for charged-uncharged pairs

# --- Born term ---
COULOMB_A_K = 167100.2      # e^2 / (4 pi eps0 k_B) in A K (the engine's constant)
# fragment -> (static permittivity of the liquid, temperature in C or None if the source gives
# none, source); None: no value known, no Born term. "table": engineeringtoolbox.com/liquid-
# dielectric-constants-d_1263.html as read on 2026-12-09; "stenutz.eu": the compound pages
# stenutz.eu/chem/solv6.php?name=... as read on 2026-12-10 (no temperature, no source given there);
# "memory": quoted from memory, no source found. Checked on 2026-12-10: of nine values first quoted
# from memory six agree with a source, two did not (DMP 20.6, MeSH 6.7 for ethanethiol) and one
# was found nowhere (CisButene).
PERMITTIVITY = {
    "AcNH2": (67.6, 91, "table"),
    "HAc": (6.2, 20, "table"),
    "Ph": (2.28, 20, "table"),
    "Bu": (1.77, 22, "table"),
    "CisButene": (1.96, 23, "memory, not found in a source (stenutz.eu has no value)"),
    "DMP": (21.26, None, "stenutz.eu, trimethyl phosphate as stand-in (first 20.6 from memory)"),
    "Et": (1.94, -178, "table"),
    "EtOH": (25.3, 20, "table"),
    "EtNH2": (6.3, 21, "table"),
    # no measured value of the liquid was found for these two (web search on 2026-12-11); stand-ins, both unconfirmed.
    # Runs that contain Arg or His are repeated with other values to see whether the choice matters.
    "Guanidine": (11.5, None, "stand-in 1,1,3,3-tetramethylguanidine, value of a thesis found by a web search on 2026-12-11 (d.lib.msu.edu/etd/18069; chemicalbook.com gives 23.1); unconfirmed"),
    "Imidazole": (39.8, 25, "stand-in 1-methylimidazole, chemeo.com as found by a web search on 2026-12-11; not confirmed as the value of the pure liquid"),
    "Me": (1.68, -182, "table"),
    "MeSH": (7.62, None, "stenutz.eu, methanethiol (first 6.7 from memory for ethanethiol; stenutz.eu: 6.90)"),
    "MeOH": (33.0, 20, "table"),
    "MeAcNH": (178.9, None, "stenutz.eu (Wikipedia: 191.3 at 32 C after Covington 2012)"),
    "MeAc": (7.07, 15, "table"),
    "MeNH2": (9.4, None, "stenutz.eu (table: 16.7 at -58 C)"),
    "PhOH": (12.4, 30, "table"),
    "Pr": (1.67, 20, "table"),
    "PrOH": (20.1, 25, "table; temperature from en.wikipedia.org/wiki/1-Propanol_(data_page) (stenutz.eu: 21.8)"),
    "Pyrrole": (8.0, 20, "experimental value cited in PMC2704921, table 2 (stenutz.eu: 7.50; same table: 12.30 at 25 C)"),
    "Azolid": (8.3, None, "stenutz.eu"),
    "TriMeN": (2.44, None, "stenutz.eu"),
    "DME": (5.02, None, "stenutz.eu as read on 2026-12-10, dimethyl ether (table: 6.18 at -15 C)"),
    # no liquid: the dielectric increment of glycine in water is positive (+22.6 per mol/l, Wyman; from memory), so a
    # region of zwitterions screens at least as well as water; the value of water at 25 C is used
    "GlyZ": (78.4, 25, "assumption: as water, from the positive dielectric increment of glycine in water"),
    "EO": (7.62, None, "triglyme as stand-in, pmc.ncbi.nlm.nih.gov/articles/PMC3981120 table 2 as found by a web search on 2026-12-10"),
}

# fragment -> (InChIKey of the profile, molecule, note); a note marks a stand-in molecule
FRAGMENTS = {
    "AcNH2": ("DLFVBJFMPXGRIB-UHFFFAOYSA-N", "acetamide", ""),
    "HAc": ("QTBSBXVTEAMEQO-UHFFFAOYSA-N", "acetic acid", ""),
    "Ph": ("UHOVQNZJYSORNB-UHFFFAOYSA-N", "benzene", ""),
    "Bu": ("IJDNQMDRQITEOD-UHFFFAOYSA-N", "n-butane", ""),
    "CisButene": ("IAQRGUVFOMOMEM-ARJAWSKDSA-N", "cis-2-butene", ""),
    "DMP": ("WVLBCYQITXONBZ-UHFFFAOYSA-N", "trimethyl phosphate", "stand-in for dimethyl phosphate (no profile)"),
    "Et": ("OTMSDBZUPAUEDD-UHFFFAOYSA-N", "ethane", ""),
    "EtOH": ("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "ethanol", ""),
    "EtNH2": ("QUSNBJAOOMFDIB-UHFFFAOYSA-N", "ethylamine", ""),
    "Guanidine": ("XSQUKJJJFZCRTK-UHFFFAOYSA-N", "urea", "stand-in for guanidine (no profile)"),
    "Imidazole": ("LXBGSDVWAMZHDD-UHFFFAOYSA-N", "2-methylimidazole", "stand-in for imidazole (no profile)"),
    "Me": ("VNWKTOKETHGBQD-UHFFFAOYSA-N", "methane", ""),
    "MeSH": ("LSDPWZHWYPCBBB-UHFFFAOYSA-N", "methanethiol", ""),
    "MeOH": ("OKKJLVBELUTLKV-UHFFFAOYSA-N", "methanol", ""),
    "MeAcNH": ("OHLUUHNLEMFGTQ-UHFFFAOYSA-N", "N-methylacetamide", ""),
    "MeAc": ("KXKVLQRXCPHEJC-UHFFFAOYSA-N", "methyl acetate", ""),
    "MeNH2": ("BAVYZALUXZFZLV-UHFFFAOYSA-N", "methylamine", ""),
    "PhOH": ("ISWSIDIOOBJBQZ-UHFFFAOYSA-N", "phenol", ""),
    "Pr": ("ATUOYWHBWRKTHZ-UHFFFAOYSA-N", "propane", ""),
    "PrOH": ("BDERNNFJNOPAEC-UHFFFAOYSA-N", "1-propanol", ""),
    "Pyrrole": ("KAESVJOAVNADME-UHFFFAOYSA-N", "pyrrole", ""),
    "Azolid": ("RWRDLPDLKQPQOW-UHFFFAOYSA-N", "pyrrolidine", ""),
    "H2O": ("XLYOFNOQVPJJNP-UHFFFAOYSA-N", "water", ""),
    "TriMeN": ("GETQZCLCWQTVFV-UHFFFAOYSA-N", "trimethylamine", ""),
}
# further molecules: checks and fragments outside AA_V01
EXTRA = {
    "DME": ("LCGLNKUTAGEVQW-UHFFFAOYSA-N", "dimethyl ether", ""),
    # -CH2-CH2-O- inside a chain: diglyme minus 1,2-dimethoxyethane, both with O-C-C-O gauche
    # (tools/diff_profile.py, own profile file EO.sigma only)
    "EO": ("none", "ethylene oxide unit", ""),
    # serine part of the phosphatidylserine head (own profile GlyZ.sigma only)
    "GlyZ": ("none", "glycine zwitterion", ""),
    "Hexane": ("VLKZOEOYAKHREP-UHFFFAOYSA-N", "n-hexane", ""),
    "Octanol": ("KBPLFHHGFOOTCA-UHFFFAOYSA-N", "1-octanol", ""),
    "NMeImidazole": ("MCTWTZJPVLRJOU-UHFFFAOYSA-N", "N-methylimidazole", ""),
    "Pyrazole": ("WTKZEGDFNFYCGP-UHFFFAOYSA-N", "pyrazole", ""),
}
UNCHARGED = {"HAcN": "HAc", "DMPN": "DMP", "GuanidineP": "Guanidine", "ImidazoleP": "Imidazole", "MeNH2P": "MeNH2",
             "PhOHN": "PhOH", "MeSHN": "MeSH", "AzolidP": "Azolid", "TriMeNP": "TriMeN"}
# charged fragment -> (profile file <name>.sigma, molecule). TriMeNP stands for the choline
# nitrogen in every molecule of the thesis, which has no N-H: tetramethylammonium.
IONS = {
    "HAcN": ("HAcN", "acetate"),
    "DMPN": ("DMPN", "dimethyl phosphate anion"),
    "PhOHN": ("PhOHN", "phenolate"),
    "MeSHN": ("MeSHN", "methanethiolate"),
    "GuanidineP": ("GuanidineP", "guanidinium"),
    "ImidazoleP": ("ImidazoleP", "imidazolium"),
    "MeNH2P": ("MeNH2P", "methylammonium"),
    "AzolidP": ("AzolidP", "pyrrolidinium"),
    "TriMeNP": ("TetraMeNP", "tetramethylammonium"),
}


class Molecule:
    def __init__(self, path):
        self.profile_dir = os.path.dirname(os.path.abspath(path))
        with open(path, encoding="ascii", errors="replace") as fh:
            lines = fh.read().splitlines()
        meta = json.loads(lines[0].split("meta:", 1)[1])
        rows = [l.split() for l in lines[1:] if l.strip() and not l.startswith("#")]
        if len(rows) != 153:
            raise ValueError(f"{path}: {len(rows)} rows, expected 153 (three profiles)")
        sig = np.array([float(r[0]) for r in rows])
        if not np.allclose(sig, np.tile(SIGMA, 3), atol=1e-9):
            raise ValueError(f"{path}: unexpected sigma grid")
        self.psigma_a = np.array([float(r[1]) for r in rows])   # A^2, NHB / OH / OT
        self.area = float(meta["area [A^2]"])
        self.volume = float(meta["volume [A^3]"])
        self.name = str(meta.get("name", ""))
        self.charge = int(round(float(meta.get("charge [e]", 0))))
        self.clipped = float(meta.get("clipped area [A^2]", 0.0))
        self.note = ""
        self.disp_flag = meta.get("disp. flag")
        self.disp_eps = meta.get("disp. e/kB [K]")
        if abs(self.psigma_a.sum() - self.area) > 0.02 * self.area:
            raise ValueError(f"{path}: profile sums to {self.psigma_a.sum():.2f} A^2, area is {self.area:.2f}")
        self.p = self.psigma_a / self.psigma_a.sum()


def exchange_matrix(t_k):
    """exp(-DeltaW / RT) for the 153 x 153 segment pairs."""
    c_es = A_ES + B_ES / (t_k * t_k)
    types = np.repeat(np.arange(3), 51)          # 0 NHB, 1 OH, 2 OT
    s = np.tile(SIGMA, 3)
    sm, sn = s[:, None], s[None, :]
    cc = np.zeros((3, 3))
    cc[1, 1], cc[2, 2], cc[1, 2], cc[2, 1] = C_OH_OH, C_OT_OT, C_OH_OT, C_OH_OT
    c_hb = np.where(sm * sn < 0.0, cc[types[:, None], types[None, :]], 0.0)
    dw = c_es * (sm + sn) ** 2 - c_hb * (sm - sn) ** 2
    return np.exp(-dw / (R_KCAL * t_k))


def ln_gamma_segments(ew, p):
    """ln of the segment activity coefficients of a segment population p (sums to 1)."""
    aa = ew * p[None, :]
    g = np.ones_like(p)
    for _ in range(5000):
        gn = 1.0 / (aa @ g)
        done = np.max(np.abs(gn - g) / g) < 1e-10
        g = 0.5 * (g + gn)
        if done:
            return np.log(g)
    raise RuntimeError("segment activity coefficients did not converge")


# COSMO-SAC-dsp (Hsieh, Lin, Vrabec, Fluid Phase Equilib. 367 (2014) 109): dispersion as a
# one-constant Margules term, G_ex/RT = A x1 x2 with A = w [(e1 + e2)/2 - sqrt(e1 e2)], e the
# mean atomic dispersion parameter of the molecule (in the profile files). w is negative for
# water + acceptor-only, for -COOH + non-hydrogen-bonding or donor-acceptor, and for water +
# -COOH (eq. 11). 0.27027 as in the NIST implementation (the paper prints 0.275); it gives
# the paper's table 6 (n-pentane in water 0.7429, n-heptane in acetic acid -0.8758).
W_DSP = 0.27027
DSP = True                # --dsp off: COSMO-SAC 2010 without the term (AA_C01 ... AA_C06)
DONOR_STATE = "dilute"    # --donor-state half: every pair at equal surface fractions (AA_C01 ... AA_C06)
DONORS = ("HB-DONOR-ACCEPTOR", "COOH")


def dsp_constant(m1, m2):
    if not DSP or m1.charge or m2.charge or m1.disp_eps is None or m2.disp_eps is None or m1 is m2:
        return 0.0
    f = {m1.disp_flag, m2.disp_flag}
    neg = f == {"H2O", "HB-ACCEPTOR"} or f == {"H2O", "COOH"} or f == {"COOH", "NHB"} or f == {"COOH", "HB-DONOR-ACCEPTOR"}
    e1, e2 = m1.disp_eps, m2.disp_eps
    return (-W_DSP if neg else W_DSP) * (0.5 * (e1 + e2) - math.sqrt(e1 * e2))


class Model:
    def __init__(self, t_k):
        self.t = t_k
        self.ew = exchange_matrix(t_k)

    def chi_bead(self, m1, m2, nseg):
        """chi of two beads of the uncharged fragments m1 and m2, in kT.
        Residual part: N_seg segments at equal surface fractions. Exception (DONOR_STATE
        "dilute"): a fragment with hydrogen-bond donor surface (alcohol, acid, amine, amide)
        against one with no hydrogen-bonding surface takes the donor at infinite dilution. At
        equal surface fractions the donors still pair with each other (pure acetic acid or
        ethanol stays associated when alkane is mixed in), so that value is the cost of a
        contact in the associated liquid; in the particle model the association is the beads
        meeting each other, and the single buried group has lost its hydrogen bonds.
        Dispersion part: the Margules constant A itself. The term is written for molecules of
        equal size, as the beads are, and its parameter is a mean over the atoms."""
        if DONOR_STATE == "dilute" and m1.disp_flag in DONORS and m2.disp_flag == "NHB":
            res = self.omega(m1, m2)
        elif DONOR_STATE == "dilute" and m2.disp_flag in DONORS and m1.disp_flag == "NHB":
            res = self.omega(m2, m1)
        else:
            res = self.chi_segment(m1, m2)
        return nseg * res + dsp_constant(m1, m2)

    def pure(self, m):
        # kept on the object itself: a table keyed by id() would hand a dead object's result
        # to a new one that happens to get the same address
        cache = m.__dict__.setdefault("_ln_gamma", {})
        if self.t not in cache:
            cache[self.t] = ln_gamma_segments(self.ew, m.p)
        return cache[self.t]

    def ln_gamma(self, m1, m2, x1):
        """(residual, combinatorial + dispersion) parts of ln gamma_1 and ln gamma_2 of a binary mixture."""
        x = np.array([x1, 1.0 - x1])
        ms = (m1, m2)
        pmix = (x[0] * m1.psigma_a + x[1] * m2.psigma_a) / (x[0] * m1.area + x[1] * m2.area)
        lg = ln_gamma_segments(self.ew, pmix)
        q = np.array([m.area for m in ms]) / Q0
        r = np.array([m.volume for m in ms]) / R0
        l = Z_COORD / 2 * (r - q) - (r - 1)
        out = []
        for i, m in enumerate(ms):
            res = m.area / AEFF * float(np.sum(m.p * (lg - self.pure(m))))
            phi_x = r[i] / float(x @ r)
            theta_phi = (q[i] / float(x @ q)) / phi_x
            comb = math.log(phi_x) + Z_COORD / 2 * q[i] * math.log(theta_phi) + l[i] - phi_x * float(x @ l)
            out.append((res, comb + dsp_constant(m1, m2) * (1.0 - x[i]) ** 2))
        return out

    def ln_gamma_inf(self, solute, solvent):
        res, comb = self.ln_gamma(solute, solvent, 0.0)[0]
        return res + comb, res

    def chi_segment(self, m1, m2, theta=0.5):
        """Residual excess free energy per segment over theta (1 - theta), in kT."""
        pmix = theta * m1.p + (1.0 - theta) * m2.p
        lg = ln_gamma_segments(self.ew, pmix)
        ge = theta * float(np.sum(m1.p * (lg - self.pure(m1)))) + (1.0 - theta) * float(np.sum(m2.p * (lg - self.pure(m2))))
        return ge / (theta * (1.0 - theta))

    def omega(self, solute, solvent):
        """Excess chemical potential per segment of `solute` segments dilute in `solvent`, in kT."""
        return float(np.sum(solute.p * (self.pure(solvent) - self.pure(solute))))


# ---------------------------------------------------------------- water pairs from measurement
# COSMO-SAC is a correlation; where the limiting activity coefficient of a fragment's molecule in
# water has been measured, the measurement is the better source for that pair (the usual practice
# for DPD parameters: chi from infinite-dilution activity coefficients, a model only where there
# is no measurement). The model stays the tool that turns the molecule into a bead: its error in
# ln(gamma_inf) of the measured molecule, per surface segment of that molecule, times N_seg is
# added to chi(fragment, water). All other pairs, and the charged fragments, stay with the model.
# fragment -> (profile name of the measured molecule, molecule, [(T / K, gamma_inf)], source)
# Measured limiting activity coefficients in water (solute at infinite dilution, pure liquid solute as
# reference). Every value was read from the source named (2026-12-10); "1/x" marks a value converted
# from the solubility of the hydrocarbon in water. fragment: (profile, molecule, [(T/K, gamma_inf)], source)
_HEXANE = ("Hexane", "n-hexane", [(293.15, 4.0e5), (298.15, 4.3e5), (303.15, 4.8e5), (313.15, 4.3e5), (323.15, 4.0e5)],
           "Hefter, IUPAC Solubility Data Series 37 (1989), evaluation, 1/x")
MEASURED_WATER = {
    "Me": _HEXANE, "Et": _HEXANE, "Pr": _HEXANE, "Bu": _HEXANE, "Hexane": _HEXANE,
    "CisButene": ("Hexene1", "1-hexene", [(298.15, 8.8e4)], "Maczynski and Hefter, IUPAC Solubility Data Series 37 (1989), evaluation, 1/x"),
    "Ph": ("Ph", "benzene", [(288.15, 2463), (293.15, 2463), (298.15, 2445), (303.15, 2392), (308.15, 2326), (313.15, 2242), (318.15, 2174), (323.15, 2079)],
           "Hefter, IUPAC Solubility Data Series 37 (1989), recommended values, 1/x"),
    "MeOH": ("MeOH", "methanol", [(283.15, 1.40), (293.15, 1.55), (303.15, 1.71), (308.15, 1.80), (313.15, 1.88), (318.15, 1.95), (323.15, 2.02)],
             "Vrbka, Fenclova, Lastovka, Dohnal, Fluid Phase Equilib. 237 (2005) 123"),
    "EtOH": ("EtOH", "ethanol", [(283.15, 3.13), (298.15, 3.91), (303.15, 4.14), (308.15, 4.43), (313.15, 4.66), (318.15, 4.85), (323.15, 5.03)],
             "Vrbka et al. 2005; 298.15 K: Dohnal, Fenclova, Vrbka, J. Phys. Chem. Ref. Data 35 (2006) 1621"),
    "PrOH": ("PrOH", "1-propanol", [(283.15, 11.2), (293.15, 13.5), (303.15, 15.3), (308.15, 16.1), (313.15, 16.7), (318.15, 17.5), (323.15, 18.1)],
             "Vrbka et al. 2005"),
    "MeAc": ("MeAc", "methyl acetate", [(303.25, 26.2), (313.25, 28.4), (323.25, 29.8)],
             "Atik, Gruber, Krummen, Gmehling, J. Chem. Eng. Data 49 (2004) 1429"),
    "MeAcNH": ("MeAcNH", "N-methylacetamide", [(333.15, 1.70), (343.15, 1.78), (353.15, 1.82)],
               "Bernauer and Dohnal, J. Chem. Eng. Data 53 (2008) 2622"),
    # 293.2 K: Henry constant 26 kPa (O'Farrell and Waghorne, J. Chem. Eng. Data 55 (2010) 1655) over the vapour pressure 7.95 kPa
    "EO": ("DMOEg", "1,2-dimethoxyethane", [(293.2, 3.27), (318.15, 7.25), (328.15, 8.97)],
           "Ondo and Dohnal, Fluid Phase Equilib. 262 (2007) 121; 293.2 K from the Henry constant of O'Farrell and Waghorne 2010"),
}
# Molecules with a measured value that anchor nothing: they show how well the rule carries over.
CHECK_WATER = {
    "Toluene": ("toluene", [(298.15, 9.6e3), (308.95, 8570), (313.25, 8090), (318.25, 7720), (323.15, 7110)], "IUPAC SDS 37 (298 K, 1/x); Atik et al. 2004"),
    "Dioxane": ("1,4-dioxane", [(288.15, 5.17), (298.15, 5.88), (308.15, 6.70)], "Ondo and Dohnal 2007"),
    "DME": ("dimethyl ether", [(298.15, 9.5)], "Henry constant (Sander compilation) over the vapour pressure of Horstmann et al. 2004, ideal vapour"),
}
ANCHOR = False            # --anchor on: AA_C08


def ln_gamma_measured(points, t_k):
    """ln(gamma_inf) at t_k from measured points: the single value, or the straight line in 1/T
    through the points (least squares), not followed further than 20 K beyond them."""
    if len(points) == 1:
        return math.log(points[0][1])
    x = np.array([1.0 / p[0] for p in points])
    y = np.array([math.log(p[1]) for p in points])
    b, a = np.polyfit(x, y, 1)
    t = min(max(t_k, min(p[0] for p in points) - 20.0), max(p[0] for p in points) + 20.0)
    return float(a + b / t)


def anchor_molecule(name, mols):
    if name in mols:
        return mols[name]
    cache = mols.setdefault("__anchor__", {})
    if name not in cache:
        # Auxiliary profiles belong to this set, including when comparing multiple directories.
        path = os.path.join(mols["H2O"].profile_dir, name + ".sigma")
        if not os.path.isfile(path):
            sys.exit(f"missing anchor profile: {path}")
        cache[name] = Molecule(path)
    return cache[name]


def water_anchor(md, frag, mols, nseg):
    """(correction of chi(frag, water) per bead in kT, model ln gamma_inf, measured ln gamma_inf) or None."""
    e = MEASURED_WATER.get(frag)
    if e is None:
        return None
    m = anchor_molecule(e[0], mols)
    model = md.ln_gamma_inf(m, mols["H2O"])[0]
    meas = ln_gamma_measured(e[2], md.t)
    return nseg * (meas - model) / (m.area / AEFF), model, meas


# ---------------------------------------------------------------- alkane pairs from measurement
# Where both the limiting activity coefficient in water and the distribution between water and
# cyclohexane of a fragment's molecule have been measured, the two give the limiting activity
# coefficient in cyclohexane:  ln g(cyclohexane) = ln g(water) - ln K + ln(rho_c / rho_w), with
# K = c(cyclohexane) / c(water) in mol/L. The model's error on it, per surface segment of the molecule,
# times N_seg is added to chi(fragment, alkyl fragment), as for the water pairs. Only the alcohols have
# both measurements and an error beyond the scatter of the measured distribution coefficients
# (`partition` prints the table). 1-propanol has no measured distribution coefficient and takes the
# error per segment of ethanol. Measured at 25 C; the correction in kT is used at every temperature.
# fragment: (profile of the measured molecule, molecule, log10 K at 25 C)
_WOLFENDEN = "Wolfenden, Lewis, Yuan, Carter, PNAS 112 (2015) 7484"
MEASURED_ALKANE = {
    "MeOH": ("MeOH", "methanol", -2.82),
    "EtOH": ("EtOH", "ethanol", -1.83),
    "PrOH": ("EtOH", "ethanol", -1.83),
}
ALKYL = ("Me", "Et", "Pr", "Bu", "Hexane")
ANCHOR_ALKANE = False     # --anchor-alkane on: AA_C09
RHO_CYCLOHEXANE, RHO_WATER = 773.9 / 84.16, 55.34      # mol/L at 25 C


def alkane_anchor(md, frag, mols, nseg):
    """(correction of chi(frag, alkyl) per bead in kT, model ln gamma_inf in cyclohexane, measured) or None."""
    e = MEASURED_ALKANE.get(frag)
    if not ANCHOR_ALKANE or e is None:
        return None
    m = anchor_molecule(e[0], mols)
    ref = Model(298.15)
    model = ref.ln_gamma_inf(m, anchor_molecule("Cyclohexane", mols))[0]
    water = [w for w in MEASURED_WATER.values() if w[0] == e[0]][0]
    meas = ln_gamma_measured(water[2], 298.15) - math.log(10.0) * e[2] + math.log(RHO_CYCLOHEXANE / RHO_WATER)
    return nseg * (meas - model) / (m.area / AEFF), model, meas


def load(profile_dir, table):
    """Profiles of the fragments in `table`: <fragment>.sigma (the fragment's own molecule, as
    tools/orca_profiles.py writes it) if the directory has it, else <InChIKey>.sigma."""
    out = {}
    for frag, (key, _, note) in table.items():
        own = os.path.join(profile_dir, frag + ".sigma")
        path = own if os.path.exists(own) else os.path.join(profile_dir, key + ".sigma")
        if os.path.exists(path):
            out[frag] = Molecule(path)
            out[frag].note = "" if path == own else note
    return out


def load_ions(profile_dir, table=None):
    out = {}
    for frag, (fname, _) in (table or IONS).items():
        path = os.path.join(profile_dir, fname + ".sigma")
        if os.path.exists(path):
            m = Molecule(path)
            q = -float(np.sum(m.psigma_a * np.tile(SIGMA, 3)))
            if m.charge == 0 or abs(q - m.charge) > 0.1:
                raise ValueError(f"{path}: charge {m.charge}, profile holds {q:+.2f} e")
            out[frag] = m
    return out


class Population:
    """Segments of several molecules taken together (a neutral ion pair)."""
    def __init__(self, *ms):
        self.psigma_a = sum(m.psigma_a for m in ms)
        self.area = float(self.psigma_a.sum())
        self.p = self.psigma_a / self.area


def split_pairs(m, cations, anions):
    """Least-squares split of m[(c, a)] into one value per ion, v[c] + v[a] ~ m[(c, a)], with
    equal means of the cation and the anion values; returns v and the rms of the remainder."""
    tab = np.array([[m[(c, a)] for a in anions] for c in cations])
    g = tab.mean()
    v = {c: g / 2 + tab[i].mean() - g for i, c in enumerate(cations)}
    v.update({a: g / 2 + tab[:, j].mean() - g for j, a in enumerate(anions)})
    rest = np.array([[tab[i, j] - v[c] - v[a] for j, a in enumerate(anions)] for i, c in enumerate(cations)])
    return v, float(np.sqrt((rest ** 2).mean()))


def pair_chi(md, pop, x, nseg, state):
    """chi of a bead of the neutral pair population `pop` against the uncharged fragment `x`.
    "half": from the mixture at equal surface fractions, as for the uncharged pairs.
    "dilute": excess chemical potential of the pair at infinite dilution in pure x, counted from
    the pure pair liquid. Then the difference between two surroundings x and y is the transfer
    free energy of the dilute pair between them as COSMO-SAC gives it, without the pair liquid;
    in a regular solution both states give the same chi."""
    if state == "half":
        return nseg * md.chi_segment(pop, x)
    if state == "dilute":
        return nseg * float(np.sum(pop.p * (md.pure(x) - md.pure(pop))))
    sys.exit("--ion-state must be half or dilute")


def water_permittivity(t_k):
    """Static permittivity of water (the engine's formula, ewald.rs)."""
    t = t_k - 273.15
    return 87.740 - 0.40008 * t + 9.398e-4 * t * t - 1.410e-6 * t * t * t


def born_radius(ion):
    """Radius (A) of the sphere with the area of the ion's COSMO cavity."""
    return math.sqrt(ion.area / (4.0 * math.pi))


def born_a(ion, x, t_k):
    """Born term of a_ij for the ion and the uncharged fragment named x at t_k: transfer of the
    charge from water into the liquid of x. 0 for water and where no permittivity is known."""
    if x == "H2O" or PERMITTIVITY.get(x) is None:
        return 0.0
    kt = ion.charge ** 2 * COULOMB_A_K / (t_k * 2.0 * born_radius(ion)) * (1.0 / PERMITTIVITY[x][0] - 1.0 / water_permittivity(t_k))
    return GROOT_WARREN * (t_k / T_REF) * kt


def ion_values(md, mols, ions, uncharged, nseg, a_set, state="half", born=True):
    """a[(ion, x)] for the charged fragments `ions` and the uncharged fragments `uncharged`
    from neutral pairs (see the module text), plus the Born term if `born`; a_set(p, q): the
    set's ion-ion values.
    Returns a, the pair values m[x][(c, a)] and the rms remainder of the split per x."""
    cations = [n for n, m in ions.items() if m.charge > 0]
    anions = [n for n, m in ions.items() if m.charge < 0]
    pops = {(c, a): Population(ions[c], ions[a]) for c in cations for a in anions}
    out, pairs, rest = {}, {}, {}
    for x in uncharged:
        m = {k: a_from_chi(pair_chi(md, pop, mols[x], nseg, state), md.t) for k, pop in pops.items()}
        sums = {(c, a): 2.0 * m[(c, a)] + (a_set(c, c) + a_set(a, a) + 2.0 * a_set(c, a)) / 4.0 - A_II for c, a in m}
        v, rest[x] = split_pairs(sums, cations, anions)
        pairs[x] = m
        for n in ions:
            out[(n, x)] = v[n] + (born_a(ions[n], x, md.t) if born else 0.0)
    return out, pairs, rest


def ion_ion(kind, old, new):
    """The ion-ion values the charged-uncharged values are made for: "parents", those of the
    uncharged parents (new[(p, q)], what the engine uses with --elec ewald, where the Coulomb
    interaction is explicit), or "set", those of the template (old[(p, q)], 50 like and 1
    opposite charges, which stand in for the Coulomb interaction at short range)."""
    if kind == "parents":
        return lambda p, q: new[(UNCHARGED[p], UNCHARGED[q])]
    if kind == "set":
        return lambda p, q: old[(p, q)]
    sys.exit("--ion-ion must be parents or set")


def ion_transfer(md, ion, partner, x):
    """For comparison only, not used for the set: residual free energy (kT) of moving one whole
    ion from the 1:1 melt with `partner` into pure `x`. The single ion in an uncharged liquid is
    a separated charge, whose long-range energy COSMO-SAC does not contain."""
    salt = Population(ion, partner)
    return ion.area / AEFF * float(np.sum(ion.p * (md.pure(x) - ln_gamma_segments(md.ew, salt.p))))


def segments_per_bead(mols, bead_volume):
    """N_seg = s V_bead / a_eff, s = COSMO area of a CH2 group over its liquid volume."""
    s = (mols["Hexane"].area - mols["Bu"].area) / 2.0 / V_CH2
    return s * bead_volume / AEFF, s


def a_from_chi(chi, t_k):
    return A_II + GROOT_WARREN * (t_k / T_REF) * chi


# ---------------------------------------------------------------- particle set (MFsim text format)
def read_particle_set(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    names, charge, temps, pairs, sec = [], {}, [], [], None
    for k, l in enumerate(lines):
        s = l.strip()
        if s.startswith("[/"):
            sec = None
        elif s.startswith("["):
            sec = s.strip("[]")
        elif sec == "Particle description" and s and not s.startswith("#"):
            f = s.split()
            names.append(f[0])
            charge[f[0]] = int(float(f[3]))
        elif sec == "Particle interactions" and s and not s.startswith("#"):
            f = s.split()
            if f[0] == "Pair":
                temps = [float(v) for v in f[1:]]
            else:
                p, q = f[0].split("_", 1)
                pairs.append((k, p, q, [float(v) for v in f[1:]]))
    return lines, names, charge, temps, pairs


def variant_parent(name):
    return re.sub(r"(PD\d+|BB|SS)$", "", name)


def base_fragments(names, charge):
    return [n for n in names if charge[n] == 0 and variant_parent(n) == n]


def rule(p, q, charge, a0, ion=None):
    """a_ij of a pair of the set from the values a0(parent, parent) of the uncharged base
    fragments, with the rules AA_V01 follows; None where the value is a convention of the set
    that does not depend on the base values (same species, or two charged fragments).
    With ion(charged fragment, uncharged fragment) the charged-uncharged pairs take that value
    (within the limits the set keeps for such pairs) instead of the rule."""
    cp, cq = charge[p] != 0, charge[q] != 0
    up, uq = (UNCHARGED.get(variant_parent(n), variant_parent(n)) for n in (p, q))
    if cp and cq:
        return None                      # 50 like charges, 1 opposite charges
    if cp != cq and ion is not None:
        v = ion(variant_parent(p), uq) if cp else ion(variant_parent(q), up)
        return min(max(v, CHARGED_MIN), CHARGED_MAX)
    if up == uq:
        if cp != cq:
            return a0(up, "H2O")         # a charged fragment and its own uncharged parent
        return None                      # variants of one species: 23.03 or 22.4119
    if not cp and not cq:
        return a0(up, uq)
    ch, un = (up, uq) if cp else (uq, up)   # ch: uncharged parent of the charged one
    if un == "H2O":
        v = a0(ch, "H2O")
        v = v - abs(v - A_REF)           # a charged fragment is never less hydrophilic than the reference
    else:
        v = a0(ch, un) + a0(un, "H2O") - A_REF
    return min(max(v, CHARGED_MIN), CHARGED_MAX)


def cmd_check(args):
    mols = load(args[0], {**FRAGMENTS, **EXTRA})
    md = Model(298.15)
    print("ln(gamma_inf) at 298 K, COSMO-SAC 2010 %s against measured values" % ("with the dispersion term" if DSP else "without the dispersion term"))
    print("(measured: handbook solubilities and VLE data quoted from memory, good to a few tenths)")
    ref = [("EtOH", "H2O", 1.33), ("H2O", "EtOH", 1.0), ("MeOH", "H2O", 0.50), ("PrOH", "H2O", 2.6), ("MeAc", "H2O", 3.1),
           ("PhOH", "H2O", 4.0), ("Ph", "H2O", 7.8), ("H2O", "Ph", 5.8), ("Bu", "H2O", 9.9), ("Hexane", "H2O", 13.1),
           ("H2O", "Hexane", 7.5), ("Octanol", "H2O", 9.4)]
    err = []
    for a, b, exp in ref:
        if a not in mols or b not in mols:
            continue
        tot, res = md.ln_gamma_inf(mols[a], mols[b])
        err.append(tot - exp)
        print("  %-8s in %-8s  model %6.2f   measured %5.2f   (residual part %6.2f)" % (a, b, tot, exp, res))
    print("  mean deviation %+.2f, rms %.2f" % (np.mean(err), math.sqrt(np.mean(np.square(err)))))
    inc = (md.ln_gamma_inf(mols["Hexane"], mols["H2O"])[0] - md.ln_gamma_inf(mols["Bu"], mols["H2O"])[0]) / 2
    print("  CH2 increment of alkanes in water: model %.2f kT, measured 1.49 kT (884 cal/mol, Tanford)" % inc)
    print("  COSMO area per CH2 %.2f A^2, per real volume %.3f 1/A" % ((mols["Hexane"].area - mols["Bu"].area) / 2, segments_per_bead(mols, 1.0)[1]))
    # ethers in water: gamma_inf measured by Ondo and Dohnal, Fluid Phase Equilib. 262 (2007) 121
    # (ThermoML record trc.nist.gov/ThermoML/10.1016/j.fluid.2007.08.013, read on 2026-12-10)
    ethers = [("Et2O", "diethyl ether", [(288.15, 58.5), (298.15, 77.1), (308.15, 98.8), (318.15, 121.0)]),
              ("THF", "tetrahydrofuran", [(288.15, 14.3), (298.15, 17.6), (308.15, 20.6), (318.15, 24.0)]),
              ("Dioxane", "1,4-dioxane", [(288.15, 5.17), (298.15, 5.88), (308.15, 6.70), (318.15, 6.82)]),
              ("DMOEg", "1,2-dimethoxyethane, tgt", [(318.15, 7.25), (328.15, 8.97)]),
              ("DMOE", "1,2-dimethoxyethane, ttt", [(318.15, 7.25), (328.15, 8.97)])]
    extra = {n: Molecule(os.path.join(args[0], n + ".sigma")) for n, _, _ in ethers if os.path.exists(os.path.join(args[0], n + ".sigma"))}
    if extra:
        print("\nethers in water, ln(gamma_inf): model / measured (Ondo and Dohnal 2007)")
        dev = []
        for n, text, pts in ethers:
            if n not in extra:
                continue
            row = []
            for t, g in pts:
                v = Model(t).ln_gamma_inf(extra[n], mols["H2O"])[0]
                row.append("%3.0f K %5.2f / %5.2f" % (t, v, math.log(g)))
                if n != "DMOE":
                    dev.append(v - math.log(g))
            print("  %-26s %s" % (text, "   ".join(row)))
        print("  mean deviation %+.2f (tgt conformer for 1,2-dimethoxyethane)" % np.mean(dev))
    print("\nper-segment exchange (kT): chi_seg at theta = 1/2, and the two dilute limits")
    for a, b in [("Bu", "H2O"), ("Et", "H2O"), ("Hexane", "H2O"), ("Ph", "H2O"), ("EtOH", "H2O"), ("MeOH", "H2O"), ("MeAc", "H2O"), ("MeAcNH", "H2O"),
                 ("TriMeN", "H2O"), ("HAc", "H2O"), ("Bu", "Et"), ("Bu", "MeAc"), ("Bu", "EtOH"), ("Bu", "Ph"), ("Bu", "DMP"), ("Et", "MeAc")]:
        print("  %-7s %-7s  %7.3f   %7.3f (%s dilute)  %7.3f (%s dilute)" % (a, b, md.chi_segment(mols[a], mols[b]), md.omega(mols[a], mols[b]), a, md.omega(mols[b], mols[a]), b))


def base_matrix(mols, base, temps, nseg):
    """a0[t][(p, q)] for the uncharged base fragments."""
    out = []
    for t in temps:
        md = Model(t)
        a = {}
        for i, p in enumerate(base):
            a[(p, p)] = A_II
            for q in base[i + 1:]:
                chi = md.chi_bead(mols[p], mols[q], nseg)
                if ANCHOR and "H2O" in (p, q):
                    w = water_anchor(md, q if p == "H2O" else p, mols, nseg)
                    chi += w[0] if w else 0.0
                for x, y in ((p, q), (q, p)):
                    if x in ALKYL:
                        w = alkane_anchor(md, y, mols, nseg)
                        chi += w[0] if w else 0.0
                a[(p, q)] = a[(q, p)] = a_from_chi(chi, t)
        out.append(a)
    return out


def cmd_ions(args):
    """Charged fragments from the ions' own profiles: pair values, values per ion, checks."""
    vb = opt(args, "--bead-volume", 68.8)
    mols = load(args[0], {**FRAGMENTS, **EXTRA})
    lines, names, charge, temps, pairs = read_particle_set(args[1])
    base = base_fragments(names, charge)
    ions = load_ions(args[0])
    nseg, _ = segments_per_bead(mols, vb)
    col = temps.index(310.0)
    old = {}
    for _, p, q, v in pairs:
        old[(p, q)] = old[(q, p)] = v[col]
    print("%-11s %-26s %6s %8s %8s" % ("fragment", "molecule", "area", "charge", "clipped"))
    for n, m in ions.items():
        print("%-11s %-26s %6.1f %+8.2f %8.1f" % (n, IONS[n][1], m.area, -float(np.sum(m.psigma_a * np.tile(SIGMA, 3))), m.clipped))
    md = Model(310.0)
    cols = [x for x in ("H2O", "MeOH", "EtOH", "MeAcNH", "MeAc", "DMP", "TriMeN", "Ph", "Et", "Bu") if x in base]
    kind = opt_text(args, "--ion-ion", "parents")
    a_ii = ion_ion(kind, old, base_matrix(mols, base, [310.0], nseg)[0])
    state = opt_text(args, "--ion-state", "half")
    born = born_mode(opt_text(args, "--born", "pair")) == "pair"
    a0, pm, rest = ion_values(md, mols, ions, cols, nseg, a_ii, state, False)
    a = {k: v + (born_a(ions[k[0]], k[1], 310.0) if born else 0.0) for k, v in a0.items()}
    print("\n1) neutral cation-anion pair as one population against an uncharged fragment (state: %s), %.2f segments per bead, 310 K" % (state, nseg))
    print("%-22s" % "" + "".join("%8s" % x for x in cols))
    for k in pm[cols[0]]:
        print("%-11s%-11s" % k + "".join("%8.1f" % pm[x][k] for x in cols))
    print("\n2) value per ion (made for the ion-ion values: %s; limits of the set %.1f / %.1f)" % (kind, CHARGED_MIN, CHARGED_MAX))
    print("   lines: from the pairs; %s; AA_V01" % ("with the Born term, limits applied (* at a limit)" if born else "limits applied (* at a limit)"))
    print("%-11s" % "" + "".join("%8s" % x for x in cols))
    print("%-11s" % "permitt." + "".join("%8s" % ("%.1f" % water_permittivity(310.0) if x == "H2O" else "none" if PERMITTIVITY.get(x) is None else "%.1f" % PERMITTIVITY[x][0]) for x in cols))
    for n in ions:
        print("%-11s" % n + "".join("%8.1f" % a0[(n, x)] for x in cols))
        cl = [min(max(a[(n, x)], CHARGED_MIN), CHARGED_MAX) for x in cols]
        print("%-11s" % "" + "".join("%7.1f%s" % (c, "*" if c != a[(n, x)] else " ") for c, x in zip(cl, cols)))
        print("%-11s" % "" + "".join("%8.1f" % old[(n, x)] for x in cols))
    print("%-11s" % "remainder" + "".join("%8.2f" % rest[x] for x in cols) + "   (rms of pair sum minus the two ion values)")
    if born:
        print("\n   Born term: radius of the ion and transfer from water into a medium of permittivity 2 at 310 K")
        for n, m in ions.items():
            r = born_radius(m)
            print("   %-11s R = %.2f A, %5.1f kT" % (n, r, COULOMB_A_K / (310.0 * 2.0 * r) * (0.5 - 1.0 / water_permittivity(310.0))))
        every = [(n, x) for n in ions for x in base if x != "H2O"]
        full = ion_values(md, mols, ions, base, nseg, a_ii, state, True)[0]
        hi = sum(1 for k in every if full[k] >= CHARGED_MAX)
        lo = sum(1 for k in every if full[k] <= CHARGED_MIN)
        print("   of %d pairs of an ion with an uncharged fragment other than water, %d end at the upper and %d at the lower limit" % (len(every), hi, lo))
        print("   no permittivity, so no Born term: " + ", ".join(x for x in base if x != "H2O" and PERMITTIVITY.get(x) is None))
    alt = load_ions(args[0], {"TriMeNP": ("TriMeNP", "trimethylammonium")})
    if alt:
        a2, _, _ = ion_values(md, mols, {**ions, **alt}, cols, nseg, a_ii, state, born)
        print("\n   TriMeNP as trimethylammonium (with N-H) instead of tetramethylammonium, before the limits:")
        print("%-11s" % "TriMeNP" + "".join("%8.1f" % a2[("TriMeNP", x)] for x in cols))
    print("\n3) for comparison, not used: whole single ion moved from the 1:1 melt into the pure fragment")
    print("   (a_ij = 23.03 + 3.497 kT* transfer + (a_CA - 23.03) / 4, mean over counter-ions)")
    print("%-11s" % "" + "".join("%8s" % x for x in cols))
    for n, m in ions.items():
        row = []
        for x in cols:
            vals = [A_II + GROOT_WARREN * (310.0 / T_REF) * ion_transfer(md, m, pm_, mols[x]) + (old[(n, j)] - A_II) / 4.0
                    for j, pm_ in ions.items() if pm_.charge * m.charge < 0]
            row.append(float(np.mean(vals)))
        print("%-11s" % n + "".join("%8.1f" % v for v in row))


def born_mode(value):
    """--born: "pair" (or "on"), the term in the a_ij; "local", no term in the a_ij and the
    sections for the term of the engine; "off", neither."""
    if value not in ("on", "pair", "local", "off"):
        sys.exit("--born must be pair, local or off")
    return "pair" if value == "on" else value


def opt_text(args, name, default):
    if name in args:
        k = args.index(name)
        if k + 1 == len(args) or args[k + 1].startswith("--"):
            sys.exit(f"{name} needs a value")
        v = args[k + 1]
        del args[k:k + 2]
        return v
    return default


def opt_switch(args, name, default):
    value = opt_text(args, name, default)
    if value not in ("on", "off"):
        sys.exit(f"{name} must be on or off")
    return value == "on"


def opt(args, name, default):
    value = float(opt_text(args, name, default))
    if not math.isfinite(value) or value <= 0.0:
        sys.exit(f"{name} must be finite and positive")
    return value


def cmd_table(args):
    vb = opt(args, "--bead-volume", 68.8)
    mols = load(args[0], {**FRAGMENTS, **EXTRA})
    lines, names, charge, temps, pairs = read_particle_set(args[1])
    base = base_fragments(names, charge)
    nseg, s = segments_per_bead(mols, vb)
    print("bead volume %.1f A^3 -> %.2f segments per bead (s = %.3f 1/A)" % (vb, nseg, s))
    new = base_matrix(mols, base, [310.0], nseg)[0]
    old = {}
    col = temps.index(310.0)
    for _, p, q, v in pairs:
        old[(p, q)] = old[(q, p)] = v[col]
    x = np.array([old[(p, q)] for i, p in enumerate(base) for q in base[i + 1:]])
    y = np.array([new[(p, q)] for i, p in enumerate(base) for q in base[i + 1:]])
    print("%d pairs at 310 K: %s mean %.2f sd %.2f | COSMO-SAC mean %.2f sd %.2f | correlation %.2f" % (len(x), os.path.basename(args[1]), x.mean(), x.std(), y.mean(), y.std(), np.corrcoef(x, y)[0, 1]))
    print("pairs below a_ii: AA_V01 %d, COSMO-SAC %d" % ((x < A_II).sum(), (y < A_II).sum()))
    print("\n%-10s" % "a(.,H2O)" + "".join("%7s" % "old" + "%7s" % "new"))
    for p in sorted(base, key=lambda n: new[(n, "H2O")]):
        if p != "H2O":
            print("  %-10s %6.1f %6.1f   %s" % (p, old[(p, "H2O")], new[(p, "H2O")], mols[p].note))
    print("\nlargest changes (new - old):")
    d = sorted(((new[(p, q)] - old[(p, q)], p, q) for i, p in enumerate(base) for q in base[i + 1:]), key=lambda t: -abs(t[0]))
    for dv, p, q in d[:14]:
        print("  %-10s %-10s %6.1f -> %6.1f" % (p, q, old[(p, q)], new[(p, q)]))


def cmd_anchors(args):
    """Compare water pairs before and after the correction, independent of the write options."""
    vb = opt(args, "--bead-volume", 68.8)
    mols = load(args[0], {**FRAGMENTS, **EXTRA})
    nseg, _ = segments_per_bead(mols, vb)
    print("fragment  measured molecule               T/K   ln g model  measured   error   segments  d chi/bead   a(model) -> a")
    for t in (298.15, 310.15):
        md = Model(t)
        for f, e in MEASURED_WATER.items():
            if f not in mols:
                continue
            w = water_anchor(md, f, mols, nseg)
            chi = md.chi_bead(mols[f], mols["H2O"], nseg)
            print("%-9s %-28s %6.2f   %8.2f  %8.2f  %+6.2f   %7.1f   %+8.2f     %6.2f -> %6.2f" % (
                f, e[1], t, w[1], w[2], w[2] - w[1], anchor_molecule(e[0], mols).area / AEFF, w[0], a_from_chi(chi, t), a_from_chi(chi + w[0], t)))
    print("\nanchors and check molecules at 298.15 K: measured minus model ln g, per surface segment")
    md = Model(298.15)
    seen = {}
    for f, e in list(MEASURED_WATER.items()) + [(k, (k,) + v) for k, v in CHECK_WATER.items()]:
        if e[0] in seen:
            continue
        m = anchor_molecule(e[0], mols)
        model, meas = md.ln_gamma_inf(m, mols["H2O"])[0], ln_gamma_measured(e[2], 298.15)
        seen[e[0]] = 1
        print("%-28s model %6.2f  measured %6.2f  error %+6.2f  per segment %+7.4f  %-6s  %s" % (
            e[1], model, meas, meas - model, (meas - model) / (m.area / AEFF), "check" if f in CHECK_WATER else "anchor", e[3]))


# ---------------------------------------------------------------- water / cyclohexane distribution
# Distribution coefficients of the uncharged side-chain analogs between water and cyclohexane at
# 25 C, K = c(cyclohexane) / c(water) in mol/L (Wolfenden, Lewis, Yuan, Carter, PNAS 112 (2015) 7484,
# Table 1; read from the HTML page 2026-12-14). With the solute dilute in both phases
#   ln K = ln gamma_inf(water) - ln gamma_inf(cyclohexane) + ln(rho_c / rho_w),
# rho the molar densities of the solvents (cyclohexane 0.7739 g/cm^3 / 84.16 g/mol, water 55.34 mol/L).
# profile of the analog: (molecule, log10 K, residue, fragment of the particle set it stands for)
MEASURED_CYCLOHEXANE = {
    "Bu": ("n-butane", 4.24, "Ile", "Bu"),
    "Isobutane": ("isobutane", 4.24, "Leu", None),
    "Pr": ("propane", 4.09, "Val", "Pr"),
    "Toluene": ("toluene", 2.64, "Phe", "Ph"),
    "Me": ("methane", 2.11, "Ala", "Me"),
    "EtSMe": ("ethyl methyl sulfide", 1.91, "Met", None),
    "MeIndole3": ("3-methylindole", 1.83, "Trp", "Pyrrole"),
    "MeSH": ("methanethiol", 1.53, "Cys", "MeSH"),
    "BuNH2": ("n-butylamine", -0.27, "Lys", "EtNH2"),
    "pCresol": ("4-methylphenol", -0.31, "Tyr", "PhOH"),
    "EtOH": ("ethanol", -1.83, "Thr", "EtOH"),
    "PropionicAcid": ("propionic acid", -2.26, "Glu", None),
    "MeOH": ("methanol", -2.82, "Ser", "MeOH"),
    "HAc": ("acetic acid", -3.29, "Asp", "HAc"),
    "MeImidazole4": ("4-methylimidazole", -3.49, "His", "Imidazole"),
    "Propionamide": ("propionamide", -4.07, "Gln", None),
    "PrGuanidine": ("n-propylguanidine", -4.32, "Arg", "Guanidine"),
    "AcNH2": ("acetamide", -4.88, "Asn", "AcNH2"),
}


def cmd_partition(args):
    """Model against the measured distribution of the side-chain analogs between water and cyclohexane."""
    mols = load(args[0], {**FRAGMENTS, **EXTRA})
    md = Model(298.15)
    cyc = anchor_molecule("Cyclohexane", mols)
    shift = math.log(RHO_CYCLOHEXANE / RHO_WATER)
    water = {e[0]: e for e in MEASURED_WATER.values()}
    water.update({k: (k,) + v for k, v in CHECK_WATER.items()})
    print("analog                 residue  segments  ln g(water) model  measured   ln g(cyclohexane) model  from measurement   log K model  measured   error in ln K")
    rows = []
    for name, (mol, logk, res, frag) in MEASURED_CYCLOHEXANE.items():
        if not os.path.exists(os.path.join(args[0], name + ".sigma")):
            print("%-22s no profile" % mol)
            continue
        m = anchor_molecule(name, mols)
        gw, gc = md.ln_gamma_inf(m, mols["H2O"])[0], md.ln_gamma_inf(m, cyc)[0]
        gwm = ln_gamma_measured(water[name][2], 298.15) if name in water else None
        lnk = math.log(10.0) * logk
        err = lnk - (gw - gc + shift)
        gcm = None if gwm is None else gwm - (lnk - shift)
        rows.append((name, mol, res, frag, m.area / AEFF, gw, gwm, gc, gcm, err))
        print("%-22s %-7s %7.1f   %14.2f  %9s  %20.2f  %16s  %12.2f  %8.2f  %+10.2f" % (
            mol, res, m.area / AEFF, gw, "" if gwm is None else "%.2f" % gwm, gc, "" if gcm is None else "%.2f" % gcm,
            (gw - gc + shift) / math.log(10.0), logk, err))
    e = np.array([r[9] for r in rows])
    print("\n%d analogs: mean error in ln K %+.2f, rms %.2f (%.2f kcal/mol)" % (len(e), e.mean(), math.sqrt((e ** 2).mean()), math.sqrt((e ** 2).mean()) * R_KCAL * 298.15))
    both = [r for r in rows if r[6] is not None]
    if both:
        ew = np.array([r[6] - r[5] for r in both])
        ec = np.array([r[8] - r[7] for r in both])
        print("%d analogs with a measured ln g in water: rms error of the model in water %.2f, in cyclohexane %.2f" % (len(both), math.sqrt((ew ** 2).mean()), math.sqrt((ec ** 2).mean())))
        for r, x, y in zip(both, ew, ec):
            print("   %-20s water %+6.2f   cyclohexane %+6.2f" % (r[1], x, y))
    return rows


def cmd_write(args):
    vb = opt(args, "--bead-volume", 60.0)
    mols = load(args[0], {**FRAGMENTS, **EXTRA})
    lines, names, charge, temps, pairs = read_particle_set(args[1])
    base = base_fragments(names, charge)
    missing = [b for b in base if b not in mols]
    if missing:
        sys.exit("no profile for " + ", ".join(missing))
    nseg, s = segments_per_bead(mols, vb)
    new = base_matrix(mols, base, temps, nseg)
    old = [{} for _ in temps]
    for _, p, q, v in pairs:
        for t in range(len(temps)):
            old[t][(p, q)] = old[t][(q, p)] = v[t]
    # the rules must reproduce the template from its own base values before they are trusted
    bad = 0
    for _, p, q, v in pairs:
        for t in range(len(temps)):
            r = rule(p, q, charge, lambda a, b: old[t][(a, b)])
            if r is not None and abs(r - v[t]) > 2e-3:
                bad += 1
    print("rule check against the template: %d of %d values not reproduced" % (bad, len(pairs) * len(temps)))
    if bad:
        sys.exit("the charged-fragment rules do not reproduce the template; nothing written")
    charged = [n for n in names if charge[n] != 0 and variant_parent(n) == n]
    ions = load_ions(args[0])
    how = opt_text(args, "--charged", "pairs" if all(n in ions for n in charged) else "rules")
    ion_ion_kind = opt_text(args, "--ion-ion", "parents")
    ion_state = opt_text(args, "--ion-state", "half")
    mode = born_mode(opt_text(args, "--born", "pair"))
    if len(args) != 3 or any(s.startswith("--") for s in args):
        sys.exit("write expects a profile directory, template and output path; check the option names")
    born = mode == "pair"
    ion_tab = None
    if how == "pairs":
        missing = [n for n in charged if n not in ions]
        if missing:
            sys.exit("no ion profile for " + ", ".join(missing))
        ion_tab = [ion_values(Model(t), mols, {n: ions[n] for n in charged}, base, nseg, ion_ion(ion_ion_kind, old[k], new[k]), ion_state, born)
                   for k, t in enumerate(temps)]
        print("charged fragments: neutral pairs of their own profiles (%s); state: %s; ion-ion values: %s; Born term: %s; rms remainder of the split %.2f" % (
            ", ".join("%s = %s" % (n, IONS[n][1]) for n in charged), ion_state, ion_ion_kind, {"pair": "in the a_ij", "local": "in the engine (sections written)", "off": "none"}[mode], float(np.mean([np.mean(list(tt[2].values())) for tt in ion_tab]))))
    elif how == "rules":
        print("charged fragments: rules of the template")
    else:
        sys.exit("--charged must be pairs or rules")
    out = list(lines)
    width = max(len(p) + len(q) + 1 for _, p, q, _ in pairs) + 1
    for k, p, q, v in pairs:
        vals = []
        for t in range(len(temps)):
            r = rule(p, q, charge, lambda a, b: new[t][(a, b)], None if ion_tab is None else (lambda i, x: ion_tab[t][0][(i, x)]))
            vals.append(v[t] if r is None else max(r, 1.0))
        out[k] = ("%s_%s" % (p, q)).ljust(width) + " ".join("%.4f" % x for x in vals)
    for k, l in enumerate(out):
        if l.strip() == "[Title]":
            out[k + 1] = out[k + 1].rstrip() + " (a_ij from COSMO-SAC 2010%s)" % (" with the dispersion term" if DSP else "")
        if l.strip() == "[Version]":
            out[k + 1] = "2.0.0.0"
    stand_ins = ["%s = %s" % (f, FRAGMENTS[f][1]) for f in base if mols[f].note]
    made_for = ("made for --elec ewald, where the engine takes the ion-ion values from the uncharged parents" if ion_ion_kind == "parents"
                else "made for the ion-ion values 50 / 1 of the set")
    made_for = ("pair %s, " % ("at equal surface fractions with the fragment" if ion_state == "half" else "at infinite dilution in the fragment")) + made_for
    if born:
        made_for += "; Born term with the cavity radius of the ion and the permittivity of the fragment liquid (none for %s)" % ", ".join(
            x for x in base if x != "H2O" and PERMITTIVITY.get(x) is None)
    if mode == "local":
        made_for += "; no Born term in the a_ij: for mfd --born local, with the sections [Permittivity] and [Born radius]"
    text = ("charged fragments from neutral pairs of their own profiles (%s), %s; variants and the ion-ion values in this file as in AA_V01" % (
        ", ".join("%s = %s" % (n, IONS[n][1]) for n in charged), made_for)) if ion_tab else "charged fragments and variants by the rules of AA_V01"
    model = "COSMO-SAC 2010" + (" with the dispersion term of COSMO-SAC-dsp (Hsieh, Lin, Vrabec 2014)" if DSP else "")
    if DONOR_STATE == "dilute":
        model += "; a hydrogen-bond donor fragment against a fragment without hydrogen-bonding surface: the donor at infinite dilution, every other pair at equal surface fractions"
    if ANCHOR:
        model += ("; water pairs of fragments with a measured limiting activity coefficient in water corrected by the model's error on that molecule, per segment (%s)" % "; ".join(
            "%s: %s, %s" % (f, e[1], e[3]) for f, e in MEASURED_WATER.items() if f in base))
    if ANCHOR_ALKANE:
        model += ("; alkyl pairs (%s) of fragments with a measured limiting activity coefficient in water and a measured distribution between water and cyclohexane (%s) corrected by the model's error on the limiting activity coefficient in cyclohexane, per segment (%s)" % (
            ", ".join(x for x in ALKYL if x in base), _WOLFENDEN, "; ".join("%s: %s" % (f, e[1]) for f, e in MEASURED_ALKANE.items() if f in base)))
    notes = ["# a_ij of the uncharged fragments: %s, tools/cosmo_aij.py (%s)" % (model, text),
             "# profiles: " + args[0].replace("\\", "/") + "; stand-in molecules: " + ("; ".join(stand_ins) if stand_ins else "none")]
    head = out.index("[Particle interactions]")
    out[head + 1:head + 1] = notes
    out += ["", "[Bead volume]", "# real volume per bead in A^3 used to compute the number of surface segments", "%.2f" % vb, "[/Bead volume]"]
    if mode == "local":
        if ion_tab is None:
            sys.exit("--born local needs the ion profiles (--charged pairs)")
        out += ["", "[Permittivity]",
                "# static relative permittivity of the liquid of each uncharged fragment, for the Born term with the local",
                "# permittivity (mfd --born local). Water: the engine's formula at the temperature of the run. A fragment",
                "# without a line has no known value; the engine then refuses a system that contains it."]
        out += ["%-10s %-7s # %s, %s" % (x, "%g" % PERMITTIVITY[x][0], "temperature not given" if PERMITTIVITY[x][1] is None else "%g C" % PERMITTIVITY[x][1], PERMITTIVITY[x][2])
                for x in base if PERMITTIVITY.get(x) is not None]
        out += ["[/Permittivity]", "", "[Born radius]",
                "# radius in A of the sphere with the area of the ion's COSMO cavity"]
        out += ["%-10s %-7s # %s" % (n, "%.3f" % born_radius(ions[n]), IONS[n][1]) for n in charged]
        out += ["[/Born radius]"]
    with open(args[2], "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote %s: %d pairs, bead volume %.1f A^3, %.2f segments per bead" % (args[2], len(pairs), vb, nseg))


if __name__ == "__main__":
    cmds = {"check": cmd_check, "table": cmd_table, "write": cmd_write, "ions": cmd_ions, "anchors": cmd_anchors, "partition": cmd_partition}
    if len(sys.argv) < 3 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    DSP = opt_switch(sys.argv, "--dsp", "on")
    DONOR_STATE = opt_text(sys.argv, "--donor-state", "dilute")
    ANCHOR = opt_switch(sys.argv, "--anchor", "off")
    ANCHOR_ALKANE = opt_switch(sys.argv, "--anchor-alkane", "off")
    if DONOR_STATE not in ("dilute", "half"):
        sys.exit("--donor-state must be dilute or half")
    cmds[sys.argv[1]](sys.argv[2:])
