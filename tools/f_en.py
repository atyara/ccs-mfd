"""English labels for the print figures (tools/f_figs.py, tools/f_bilder.py) when the environment has MFD_LANG=en.

The figure code keeps its German labels; tr() maps each finished label. Labels without an entry are collected in MISSING,
which the callers print, so that nothing German slips into the paper unnoticed. Output then goes to paper/fig.
"""
import os
import re

EN = os.environ.get("MFD_LANG", "") == "en"
OUT = "paper/fig" if EN else "thesis2/fig"
MISSING = set()
# share of the text width (16 cm) a plate is printed with in paper/sections/*.tex; default 1
PRINT_WIDTH = {"membranen": 0.46, "peptid_pcpg_s1": 0.75, "peptid_pc_s1": 0.75, "detergens_oben": 0.55, "rand_ende": 0.7,
               "old_surfactants": 0.62, "old_fusion": 0.94,
               "rev_membrane": 0.6, "p_vesicles": 0.75, "p_vesicles_mixed": 0.85, "p_kalata": 0.9, "p_zinc": 0.9, "p_surfactants": 0.8, "b_chains": 1.0, "b_bilayers": 0.8,
               "old_proteins": 1.0, "old_zinc": 0.8, "old_insulin": 0.8, "p_proteins": 0.9}
EXACT = {
    # diagrams
    "Abstand der Oberflächen in nm": "gap between the surfaces / nm",
    "Abstand von der Membranmitte in nm": "distance from the bilayer mid-plane / nm",
    "Abstand von der Phosphat-Ebene in nm": "distance from the phosphate plane / nm",
    "Alkyl-Beads": "alkyl beads",
    "Ankermolekül": "anchor molecule",
    "Anteil geladener Köpfe in %": "charged head groups / %",
    "Band von 5 nm Breite": "ribbon, 5 nm wide",
    "Beads je $r_\\mathrm{c}^3$": "beads per $r_\\mathrm{c}^3$",
    "Ca²⁺ + 50 mM CaCl₂": "Ca²⁺ + 50 mM CaCl₂",
    "Cholin": "choline",
    "Ester": "ester",
    "Detergens je Lipid (R)": "detergent per lipid, $R$",
    "Ethylenoxid": "ethylene oxide",
    "Fläche je Molekül in Å²": "area per molecule / Å²",
    "Flächigkeit": "flatness",
    "Kantenlänge der Schicht in nm": "edge length of the sheet / nm",
    "Ketten": "chains",
    "Kontaktwinkel durch das Öl in Grad": "contact angle through the oil / deg",
    "Kontaktwinkel in Grad": "contact angle / deg",
    "Ladungsüberschuss oben in e": "excess charge of the upper bath / e",
    "Lochanteil der Schicht nach 10 µs in %": "hole fraction of the sheet after 10 µs / %",
    "Mittel": "mean",
    "Modell (Natrium blau, Calcium rot)": "model (sodium blue, calcium red)",
    "Modell allein (AA_C07)": "model alone (AA_C07)",
    "Moleküle je Aggregat": "molecules per aggregate",
    "N = 200, ohne Born-Term": "N = 200, no Born term",
    "Oleat": "oleate",
    "Oleat im Wasser": "oleate in the water",
    "Oleat im Öl (auf polarer Fläche abgelöst)": "oleate in the oil (lifted off the polar wall)",
    "Phosphat": "phosphate",
    "Prüfmolekül": "check molecule",
    "Schicht, Vesikel": "sheet, vesicle",
    "Wasser": "water",
    "Zeit in µs": "time / µs",
    "Zylinder von 4 nm Dicke": "cylinder, 4 nm thick",
    "a(Bead, Wasser) bei 25 °C": "a(bead, water) at 25 °C",
    "a) Natrium": "a) sodium",
    "b) Calcium": "b) calcium",
    "cis-2-Buten": "cis-2-butene",
    "diffuse Schicht ohne Bindung (Gouy-Chapman)": "diffuse layer without binding (Gouy–Chapman)",
    "gebundene Peptide (von 32)": "bound peptides (of 32)",
    "größtes": "largest",
    "ln γ∞ in Wasser, COSMO-SAC": "ln γ∞ in water, COSMO-SAC",
    "ln γ∞ in Wasser, gemessen": "ln γ∞ in water, measured",
    "mit gemessener Bindungskonstante (Na⁺ 0,6 l/mol, Ca²⁺ 12 l/mol)": "with the measured binding constant (Na⁺ 0.6 L/mol, Ca²⁺ 12 L/mol)",
    "nicht ausgeglichene\nLadung je Lipid": "uncompensated charge\nper lipid / e",
    "nur\nDetergens": "detergent\nonly",
    "nur Wasser": "water only",
    "polar (Ethanol)": "polar (ethanol)",
    "unpolar (Ethan)": "non-polar (ethane)",
    "verankert (AA_C08)": "anchored (AA_C08)",
    "Ölsäure im Wasser": "oleic acid in the water",
    "Ölsäure im Öl": "oleic acid in the oil",
    "Oleat im Öl": "oleate in the oil",
    "Oleat im Wasser": "oleate in the water",
    # picture plates
    "Kette, Glycerin-Ester": "chain, glycerol ester",
    "Kette des Lipids": "lipid chain",
    "Kette des Detergens": "detergent chain",
    "Ester, Ether, Hydroxyl": "ester, ether, hydroxyl",
    "Phosphat, Carboxylat": "phosphate, carboxylate",
    "DMPC allein": "DMPC alone",
    "Lyso-PC allein": "lyso-PC alone",
    "C12E6 allein": "C12E6 alone",
    "Glycerin der Kopfgruppe (PG)": "head-group glycerol (PG)",
    "Cholin, Ammonium": "choline, ammonium",
    "Kette": "chain",
    "Carboxyl (COOH)": "carboxyl (COOH)",
    "Carboxylat": "carboxylate",
    "Natrium": "sodium",
    "Chlorid": "chloride",
    "Glycerin (PG)": "glycerol (PG)",
    "Peptid: Rückgrat": "peptide: backbone",
    "hydrophobe Seitenkette": "hydrophobic side chain",
    "Lysin": "lysine",
    "Ester, Ether": "ester, ether",
    "Dodecan": "dodecane",
    "Kette der Fettsäure": "fatty-acid chain",
    "feste Oberfläche": "fixed wall",
    "polare Oberfläche": "polar wall",
    "Ester-Oberfläche": "ester wall",
    "unpolare Oberfläche": "non-polar wall",
    "Kette, Membran": "chain, membrane",
    "Kette, Vesikel": "chain, vesicle",
    "Ester, Glycerin": "ester, glycerol",
    "Ca oder Na (hydratisiert)": "Ca or Na (hydrated)",
    "Füllung": "cargo",
    "Calcium": "calcium",
    "Calcium und 50 mM CaCl2": "calcium and 50 mM CaCl2",
    "Lyso-PC": "lyso-PC",
}
PARTS = [("% geladen", "% charged"), (", Schnitt von der Seite", ", side section"), ("von oben, obere Hälfte", "top view, upper half"), ("Oleat", "oleate"), ("Lyso-PC", "lyso-PC"), ("verteilt", "dispersed"), ("ohne", "no"), ("Schnitt", "section"), ("Aufsicht", "top view"), ("von oben", "top view")]


def tr(s):
    if not EN or not s:
        return s
    if s in EXACT:
        return EXACT[s]
    t = s
    for a, b in PARTS:
        t = t.replace(a, b)
    t = num(t)
    if t == num(s) and re.search(r"[A-Za-zÄÖÜäöü]{3}", s) and s not in SAME:
        MISSING.add(s)
    return t


def num(s):
    return re.sub(r"(\d),(\d)", r"\1.\2", s)


SAME = {"1-propanol", "DMPC", "DMPC/DMPG 3:1", "N-methylacetamide", "benzene", "ethanol", "methanol", "methyl acetate", "n-hexane", "1-hexene",
        "1,2-dimethoxyethane", "toluene", "1,4-dioxane", "dimethyl ether", "DMPE", "DMPC/DMPG", "C12E6"}        # labels that read the same in both languages


def report():
    if MISSING:
        with open(os.path.join(OUT, "_untranslated.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(MISSING)) + "\n")
        print("  %d untranslated labels, see %s/_untranslated.txt" % (len(MISSING), OUT))
    elif os.path.exists(os.path.join(OUT, "_untranslated.txt")):
        os.remove(os.path.join(OUT, "_untranslated.txt"))
