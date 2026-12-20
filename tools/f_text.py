"""Texts of the result page of the final pass (tools/export_f.py).

The first part (set-up, captions, sources) does not depend on the results. The second part, from
RESULTS on, holds every sentence that judges a result; it was written after the numbers were seen.
"""

TITLE = "MFD mit dem Partikelsatz AA_C08: alle Versuche"
SEARCH = ("Ergebnisseite zum Abschlussdurchgang der Molekularen Fragmentdynamik (MFD/DPD) mit dem Partikelsatz AA_C08: Wasser-Paare an gemessenen "
          "Grenzaktivitätskoeffizienten verankert, spannungsfreie Lipidmembranen, pH-Schalter einer Fettsäure, Elektroporation, Pexiganan, Detergens, "
          "Seife und Öltropfen, Calcium und Phosphatidylserin. Tabellen, Diagramme und drehbare 3D-Ansichten ausgewählter Läufe.")
JUMP = {0: "0 Partikelsatz", 1: "1 pH-Schalter", 2: "2 Elektroporation", 3: "3 Peptid", 4: "4 Detergens", 5: "5 Seife", 6: "6 Calcium", 7: "7 Grenzen"}
SEC = {0: "Grundlage · Der Partikelsatz AA_C08", 1: "Experiment 1 · pH-Schalter einer Fettsäure", 2: "Experiment 2 · Elektroporation durch ein Ionen-Ungleichgewicht",
       3: "Experiment 3 · Ein antimikrobielles Peptid und die Ladung der Membran", 4: "Experiment 4 · Ein Detergens in der Membran",
       5: "Experiment 5 · Seife, Säure und ein Öltropfen", 6: "Experiment 6 · Calcium und geladene Membranen", 7: "Einordnung · Was die Läufe tragen und was nicht"}

P = {
    0: ("Die Abstoßungen des Satzes kommen aus COSMO-SAC 2010 mit Dispersionsterm, gerechnet aus eigenen Sigma-Profilen (PySCF, BP86/def2-TZVP). Neu in AA_C08: Wo für ein Fragment in "
        "Wasser ein gemessener Aktivitätskoeffizient bei unendlicher Verdünnung γ∞ mit lesbarer Quelle vorliegt, wird das Paar Fragment–Wasser daran verankert. Die Abweichung "
        "ln γ∞(gemessen) − ln γ∞(Modell) wird durch die Zahl der Oberflächensegmente des Moleküls geteilt und mit den 7,50 Segmenten eines Beads malgenommen; das ergibt die Korrektur "
        "Δχ des Paars. Der gemessene Temperaturgang geht als Gerade in 1/T ein. Alle Paare ohne Wasser und alle Fragmente ohne lesbare Messung (Amine, Essigsäure, Phenol, Thiol, "
        "Imidazol, Phosphat) bleiben reines Modell. Geändert sind 22 von 1770 Paaren. Kein Wert ist an einer Simulation ausgerichtet."),
    1: ("Ölsäure, davon 0, 25, 50, 75 oder 100 % als Oleat mit Natrium als Gegenion, bei 298 K. Der Ladungsanteil ist vorgegeben. Er legt keinen eindeutigen pH-Wert fest. Zwei Startpunkte: eine periodische "
        "Doppelschicht aus 3600 Molekülen in 200 000 Wasser-Beads, spannungsfrei gehalten (150 000 Schritte, 10 µs), und 1500 Moleküle zufällig verteilt in 250 000 Wasser-Beads "
        "(Kasten 26,2 nm, 400 000 Schritte, 26 µs)."),
    2: ("Membran aus 2128 DMPC (638 nm², spannungsfrei bei dieser Lipidzahl) zwischen zwei Wänden, 150 mM NaCl, 310 K. Zusätzlich N Natrium-Ionen in den oberen und N Chlorid-Ionen "
        "in den unteren Wasserraum. Die Wände trennen die beiden Räume, Ionen können nur durch die Membran. 150 000 Schritte, das sind 10 µs. Dazu zwei Kontrollen ohne Born-Term."),
    3: ("32 Pexiganan (GIGKFLKKAKKFGKAFVKILKK-NH₂, Ladung +10, als α-Helix mit Federn zwischen den Rückgrat-Beads) in der Wasserschicht über einer Membran aus 2128 Lipiden: "
        "einmal DMPC/DMPG 3:1 als Modell einer Bakterienmembran, einmal reines DMPC. 150 mM NaCl, 310 K, Kasten 25,3 nm, 300 000 Schritte (20 µs), je zwei Läufe mit verschiedenem Start."),
    4: ("Doppelschicht aus DMPC und einem Detergens im Verhältnis R (Detergens je Lipid), von Anfang an gemischt und spannungsfrei gehalten, 200 000 Wasser-Beads, 310 K, "
        "150 000 Schritte (10 µs). Detergenzien: Lyso-PC (DMPC ohne die zweite Kette), Oleat und C12E6 mit einem Kopf aus sechs Ethylenoxid-Beads. Dazu zwei Läufe aus dem Wasser "
        "heraus: 3200 Lyso-PC um eine Membran aus 1600 DMPC (20 µs) und 800 C12E6 allein in Wasser (13 µs)."),
    5: ("Halbkugel aus 1500 Dodecan auf einer festen Oberfläche aus fixierten Beads, darüber 200 000 Wasser-Beads, Kasten 22 nm, 298 K. Drei Oberflächen (Ethanol-Beads als polare, "
        "Methylacetat-Beads als mittlere, Ethan-Beads als unpolare) und drei Flüssigkeiten: reines Wasser, 600 Oleat mit Natrium, 600 Ölsäure (150 000 Schritte, 10 µs). In einer "
        "zweiten Reihe sind die 600 Moleküle am Anfang im Öl gelöst, so wie Fettsäure in einem fettigen Schmutz (200 000 Schritte, 13 µs)."),
    6: ("Ein Vesikel aus DMPS (Durchmesser 26 nm) 0,6 nm unter einer ebenen DMPS-Membran, 310 K, Kasten 41 nm, eine Million Beads. Drei Fälle: nur die Gegenionen Ca²⁺, nur die "
        "Gegenionen Na⁺, Ca²⁺ mit zusätzlich 50 mM CaCl₂. Die Lipidzahlen folgen aus den spannungsfreien Flächen, die mit demselben Ion vorab bestimmt wurden (Abschnitt 0). "
        "In den ersten 4000 Schritten sind die Lipide festgehalten, damit sich die Ionen an die Oberflächen setzen können. In den übrigen 96 000 Schritten bewegen sie sich frei (insgesamt etwa 7 µs)."),
    7: ("Die Tabelle fasst zusammen, wie weit jeder Befund trägt. Die Oleatreihe zeigt, wie stark die Verläufe bei verschiedenen Startwerten streuen können."),
}

CAP = {
    0: ("ln γ∞: natürlicher Logarithmus des Aktivitätskoeffizienten bei unendlicher Verdünnung in Wasser bei 25 °C; je höher, desto wasserscheuer. Δχ je Bead: Korrektur des "
        "Flory-Huggins-Parameters des Paars. a: Abstoßung des Bead-Paars in k_BT je r_c; gleiche Beads stoßen sich mit 23,03 ab. Alkyl-Beads: Wert für Ethan. "
        "Die Peptid-Beads des Rückgrats tragen die Korrektur von N-Methylacetamid."),
    1: ("Zustand am Ende des Laufs. Fläche je Molekül und Schicht aus der Kastenbreite. Dicke der Kettenschicht: Halbwertsbreite des Dichteprofils der Ketten-Beads. Seitenwechsel: "
        "Moleküle, die am Ende im anderen Blatt sitzen als am Anfang. –COOH ohne Wasser: Säureköpfe mit weniger als 15 % der Wasser-Nachbarn, die ein Kopf in reinem Wasser hat. "
        "Na⁺ am Kopf: Natrium-Beads im Abstand 1,5 r_c um ein Carboxylat."),
    2: ("Schub: Ionen, die innerhalb weniger gespeicherter Zeitpunkte nacheinander die Membran durchqueren. Spannung: aus dem Ladungsprofil des letzten Drittels, gerechnet mit der "
        "Permittivität von Wasser überall, so wie die Ewald-Summe des Modells sie ansetzt. Spannung am Start: Ladung am Start mal dem Mittel in mV je e aus den Läufen mit Born-Term. "
        "Nettoladung am Start: am ersten gespeicherten Zeitpunkt; bei N = 0 ist sie nicht null, weil das Salz zufällig auf beide Räume verteilt ist. Welligkeit: größte "
        "Standardabweichung der lokalen Membranhöhe."),
    3: ("Gebunden: Schwerpunkt des Peptids höchstens 2 r_c über der Phosphat-Ebene, Mittel über die zweite Hälfte des Laufs. In der Kopfgruppenschicht: Schwerpunkt auf oder unter der "
        "Phosphat-Ebene. Seitenkette bis zur Mitte: ein Bead des Peptids näher als 1 r_c an der Membranmitte. Höhen relativ zur lokalen Membranmitte."),
    4: ("Form aus Periodizität, Löchern und eingeschlossenem Wasser. Fläche je Molekül und Schicht aus der Kastenbreite am Ende. Dicke der Kettenschicht: Halbwertsbreite des "
        "Dichteprofils der Ketten-Beads. Zum Vergleich: reines DMPC hat in diesem Satz 59,4 Å² je Lipid und eine Kettenschicht von 3,0 nm."),
    5: ("Kontaktwinkel: Kugelkappe durch die Kontur halber Öldichte, Mittel über die zweite Hälfte des Laufs, gemessen durch das Öl. 180° hieße, der Tropfen berührt die Oberfläche nur "
        "in einem Punkt, 0° hieße, das Öl breitet sich als Film aus. Nach dem Ablösen ist im Diagramm 180° eingetragen. Fettsäure am Tropfen: Ketten mit mehr als zwei Öl-Beads im "
        "Abstand r_c. Der Tropfen mit Fettsäure im Öl ist um deren Volumen größer."),
    6: ("Abstand der Oberflächen: Mittel der 20 kürzesten Abstände zwischen einem Kopf des Vesikels und einem Kopf der Membran, am Start und im Mittel der zweiten Hälfte des Laufs. "
        "Kationen an einem Kopf: im Abstand r_c um ein Phosphat oder Carboxylat. Brückend: ein Kation mit Köpfen beider Membranen im Abstand 1,5 r_c; solange die Lipide "
        "festgehalten sind, zählt der größte Wert der ersten 4000 Schritte. Ketten-Kontakte zwischen Vesikel und Membran zeigen einen Stiel, also den Beginn einer Fusion. "
        "Achsenverhältnis: kürzeste durch längste Hauptachse der Ketten-Beads des Vesikels, 1 ist eine Kugel. Füllung außerhalb: Füll-Beads weiter vom Mittelpunkt entfernt als die "
        "äußeren Köpfe."),
}
CAP0B = ("Prüfmoleküle sind an keiner Stelle in den Satz eingegangen. Fehler je Segment: (gemessen − Modell) geteilt durch die Zahl der Oberflächensegmente des Moleküls; "
         "die verankerten Fragmente hatten vor der Korrektur Fehler von −0,08 bis +0,04 je Segment.")
CAP0C = ("Je ein Lauf mit 1600 oder 2000 Lipiden in 200 000 Wasser-Beads, 310 K, spannungsfrei, 100 000 Schritte (7 µs). Fläche und Dichteprofile sind über die zweite Hälfte gemittelt. "
         "Der Kopf-Kopf-Abstand ergibt sich aus den Maxima der Cholindichte. DMPE und DMPS enthalten kein Cholin. Die letzte Zählung erfasst Lipide, die am Ende im anderen Blatt sitzen.")
CAP1B = ("Aggregate: Moleküle mit Kettenkontakt (Abstand unter 1 r_c), ab 10 Molekülen. Wasser um –COO⁻: Wasser-Beads im Abstand r_c, geteilt durch den Wert in reinem Wasser. "
         "Na⁺ am Aggregat: Natrium-Beads im Abstand 1,5 r_c um ein Carboxylat.")
STAGE = {
    0: "Ganze Box, Wasser und Salz ausgeblendet. Ketten und Glycerin-Ester tragen dieselbe Farbe.",
    1: "Ganze Box, Wasser ausgeblendet; bei verteiltem Start um das größte Aggregat zentriert.",
    2: "Wasser ausgeblendet; die Wände liegen oben und unten. Der Schnitt geht durch die Stelle des größten Ionenschubs.",
    3: "Ganze Box (25 nm), Wasser und Salz ausgeblendet. „Schnitt“ zeigt eine Scheibe von 3 nm.",
    4: "Ganze Box, Wasser und Salz ausgeblendet.",
    5: "Unterer Teil der Box, um den Tropfen zentriert, Wasser ausgeblendet. Das graue Raster markiert die feste Oberfläche.",
    6: "Scheibe von 9,5 nm durch die Mitte des Vesikels, Wasser ausgeblendet. Die Box ist periodisch: Die Membran erscheint oben und unten.",
}
SRC = {
    "n-hexane": "Hefter, IUPAC Solubility Data Series 37 (1989), Kehrwert der Löslichkeit, 20 bis 50 °C",
    "1-hexene": "Maczynski und Hefter, IUPAC Solubility Data Series 37 (1989), 25 °C",
    "benzene": "Hefter, IUPAC Solubility Data Series 37 (1989), empfohlene Werte, 15 bis 50 °C",
    "methanol": "Vrbka, Fenclová, Laštovka, Dohnal, Fluid Phase Equilib. 237 (2005) 123, 10 bis 50 °C",
    "ethanol": "Vrbka u. a. 2005; 25 °C: Dohnal, Fenclová, Vrbka, J. Phys. Chem. Ref. Data 35 (2006) 1621",
    "1-propanol": "Vrbka u. a. 2005, 10 bis 50 °C",
    "methyl acetate": "Atik, Gruber, Krummen, Gmehling, J. Chem. Eng. Data 49 (2004) 1429, 30 bis 50 °C",
    "N-methylacetamide": "Bernauer und Dohnal, J. Chem. Eng. Data 53 (2008) 2622, 60 bis 80 °C; darunter konstant gehalten",
    "1,2-dimethoxyethane": "Ondo und Dohnal, Fluid Phase Equilib. 262 (2007) 121 (45, 55 °C); 20 °C aus der Henry-Konstante von O'Farrell und Waghorne (2010)",
    "toluene": "IUPAC Solubility Data Series 37 (25 °C)",
    "1,4-dioxane": "Ondo und Dohnal 2007",
    "dimethyl ether": "Henry-Konstante (Sammlung von Sander) über dem Dampfdruck nach Horstmann u. a. 2004, idealer Dampf",
}
MEASURED = {
    "DMPC": "60,6 ± 0,5 Å², Kettenschicht 25,4 Å, Kopf-Kopf 35,3 Å bei 30 °C (Kučerka u. a. 2005)",
    "PCPG": "DMPG allein 66,2 Å² bei 37 °C (Pan u. a. 2012); für die Mischung kein Wert gelesen",
    "DMPE": "bei 37 °C im Gel (Umwandlung bei 50 °C); flüssiges POPE 60 Å² bei 35 °C (Rappolt u. a. 2003)",
    "DMPS": "kein Wert für flüssiges DMPS gefunden; DOPS 65,3 Å² bei 30 °C (Petrache u. a. 2004), POPS 62,7 Å² bei 25 °C (Pan u. a. 2014)",
    "DMPSCa": "keine Fläche gemessen; mit Ca²⁺ entsteht ein kristalliner Komplex (Hauser und Shipley 1984)",
    "DMPSCa50": "wie oben",
}
H3_BIND = "Bindet das Calcium des Modells an die Membran?"
P_BIND = ("Die Bindung von Calcium an PS ist über die Ladung gemessen, die das Wasser an der Oberfläche sieht (Zeta-Potential, ausgewertet nach Gouy, Chapman und Stern): Ein "
          "gebundenes Calcium macht aus einem Lipid der Ladung −1 einen Komplex der Ladung +1. Dieselbe Lesart ist hier auf die ebenen, spannungsfreien DMPS-Membranen aus "
          "Abschnitt 0 angewandt (2000 Lipide, nur die Gegenionen, Mittel über die zweite Hälfte der Läufe). Aufgetragen ist die Ladung je Lipid, die im Abstand d vor der "
          "Phosphat-Ebene noch nicht durch Ionen ausgeglichen ist.")
CAP_BIND = ("Ionen an einem Phosphat: im Abstand r_c (0,59 nm). Scheinbare Konstante: gebundene Ionen je freiem Lipid, geteilt durch die Konzentration des freien Ions an der "
            "Oberfläche, für eine Bezugsebene 0,3 und 0,8 nm vor der Phosphat-Ebene; als gebunden zählt alles innerhalb der Bezugsebene, die Konzentration an der Oberfläche "
            "folgt aus der Restladung (Kontakt-Theorem). Ausgleich an der Oberfläche laut Messung: Anteil der Lipidladung, den gebundene Ionen bei der gemessenen Konstante "
            "ausgleichen; daneben der Abstand, in dem die Ionen des Modells denselben Anteil erreichen. Die Vergleichskurven "
            "gelten für eine glatte Ebene mit punktförmigen Ionen bei der Fläche je Lipid des Laufs: ohne Bindung fällt die offene Ladung wie b/(b + d) mit der Gouy-Chapman-Länge "
            "b (0,15 nm für Natrium, 0,07 nm für Calcium); mit Bindung beginnt die Kurve bei der Restladung, die die gemessene Konstante lässt. Auswertung: "
            "<code>tools/ca_binding.py</code>.")
H3_EDGE = "Gegenprobe: Schicht mit freiem Rand und verteilter Start"
P_EDGE = ("Die periodische Schicht oben hat keinen Rand; um zu zerfallen, muss sie erst ein Loch bilden. Die Gegenprobe nimmt diese Hürde weg: 1200 Moleküle (DMPC und Detergens im "
          "Verhältnis R) als quadratisches Stück Doppelschicht mit freiem Rand in 250 000 Wasser-Beads (Kasten 26 nm, 200 000 Schritte, 13 µs), mit der Fläche je Molekül der "
          "periodischen Schicht derselben Mischung. Dazu dieselben 1200 Moleküle zufällig im Wasser verteilt (300 000 Schritte, 20 µs) und als Kontrollen ein Stück aus DMPC allein "
          "und Stücke aus dem Detergens allein.")
CAP_EDGE = ("Zustand am Ende des Laufs. Aggregate: Moleküle mit Kettenkontakt (unter 1 r_c), ab 10 Molekülen. Hauptachsen: Wurzeln der Eigenwerte "
            "des Gyrationstensors der Ketten-Beads des größten Aggregats, kleinste zuerst. Für eine ebene Scheibe ist die kleinste Achse die Dicke geteilt durch 3,5, die beiden "
            "großen sind je ein halber Radius. Flächigkeit: für 1500 zufällig gewählte Ketten-Beads der zweite durch den größten Eigenwert der Streuung aller Ketten-Beads im "
            "Umkreis von 4 nm, gemittelt; 1 in einer Schicht (0,93 in der periodischen Schicht mit Lyso-PC bei R = 4), etwa 0,4 in einem 5 nm breiten Band, 0,2 in einem Zylinder "
            "von 4 nm Dicke. Für kleine Mizellen sagt die Zahl nichts und ist nicht angegeben. Die Form in der Tabelle ist am Bild abgelesen. Lipid im größten: Anteil des DMPC, "
            "der im größten Aggregat sitzt. Läufe: <code>runs/run_g.sh</code>, Auswertung: <code>tools/g_analysis.py</code>.")
NOTE_EDGE = (
    "<h3>Mit freiem Rand reißt die Schicht zu Bändern, Ringen und Strängen auf</h3>"
    "<p><b>Formfolge.</b> Kein Stück zerfällt in 13 µs in mehrere Aggregate, auch nicht das aus Detergens allein. Die Form aber ändert sich mit dem Anteil des Detergens in "
    "fester Folge. Das Stück schließt sich zu einem Vesikel (DMPC allein, Lyso-PC bei R = 0,5, C12E6 bei R = 1). Mit mehr Detergens bleibt es eine offene Scheibe (Lyso-PC "
    "bei R = 1 und 2, C12E6 bei R = 2, Oleat bei R = 1, dort gebogen). Bei R = 4 reißt die Fläche auf: mit Lyso-PC zu drei verbundenen Bändern, mit C12E6 zu einem Ring, mit "
    "Oleat zu vier verbundenen Strängen (schon bei R = 2 zu einem verzweigten Strang). Lyso-PC und C12E6 allein bilden je einen Ring.</p>"
    "<p><b>Flächigkeit.</b> Die Kennzahl fällt von 0,93 im Vesikel über etwa 0,65 in der offenen Scheibe auf 0,38 bis 0,45 bei R = 4 und auf 0,27 und 0,31 im reinen "
    "Detergens.</p>"
    "<p><b>Verteilter Start.</b> Hier entstehen getrennte Mizellen, die Lipid und Detergens im vorgelegten Verhältnis enthalten. Mit C12E6 wachsen sie bei R = 0,5 in 20 µs "
    "zu fünf Scheiben mit bis zu 395 Molekülen zusammen; bei R = 4 bleiben acht Aggregate mit 31 bis 254. Mit Lyso-PC unterscheiden sich die beiden Verhältnisse kaum "
    "(16 Aggregate mit 37 bis 131 Molekülen gegen 20 mit 27 bis 128); bei R = 4 ändert sich die Zahl in den letzten 8 µs nicht mehr.</p>")
X0_ITEMS = [("dmpc", "DMPC", "59,4 Å² je Lipid"), ("dmpc_dmpg", "DMPC/DMPG 3:1, 150 mM NaCl", "60,1 Å² je Lipid"), ("dmpe", "DMPE", "62,6 Å² je Lipid")]

FOOTER = ("<h3 style=\"margin-top:0\">Aufbau</h3><ul>"
          "<li>Engine mfd (Rust, CUDA) auf einer RTX A4000. Standardeinstellungen <code>--set data/AA_C08_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local</code>, "
          "310 K, die Läufe mit Fettsäure und Öltropfen bei 298 K. Treiber: <code>runs/run_f.sh</code>, Auswertung: <code>runs/analyse_f.sh</code>; Gegenprobe zum Detergens: "
          "<code>runs/run_g.sh</code>, <code>runs/run_g2.sh</code>.</li>"
          "<li>Der Befehl <code>python tools/cosmo_aij.py write data/cosmo_pyscf data/AA_V01_GlyZ.txt data/AA_C08_v68.8.txt --bead-volume 68.8 --born local --anchor on</code> erzeugt den Partikelsatz. "
          "Mit <code>--anchor off</code> entstehen die Abstoßungswerte von AA_C07. Die aktuelle Datei enthält zusätzlich die Permittivitäten von Imidazol und Guanidin.</li>"
          "<li>Zeitangaben nach der Umrechnung der Dissertation (ein Schritt etwa 68 ps); sie sind als Größenordnung zu lesen.</li>"
          "<li>Die <a href='../paper/main.pdf'>Arbeit mit Literaturverzeichnis</a> enthält die Versuchsprotokolle. "
          "Die Anhänge C bis E beschreiben die Langläufe mit Oleat, die Neustarts an Wasserbrücken und die Mischungsreihe.</li>"
          "<li>Die <a href='../thesis2/results.json'>Kennzahlen</a> und die <a href='../paper/REPRODUCE.md'>Hinweise zur Reproduktion</a> liegen dem Manuskript bei.</li>"
          "<li>Die <a href='../thesis2/bridge_trials.csv'>294 Neustarts an Wasserbrücken und ihren Vorstufen</a> sind einzeln dokumentiert. "
          "Die <a href='../thesis2/bridge_energy.json'>lokale Energieauswertung</a> enthält alle vier Stellen mit beiden Verläufen.</li></ul>")

# ------------------------------------------------------------------------------------------ RESULTS
H1 = "Sechs Laborbefunde im Vergleich mit dem MFD-Modell AA_C08"
LEDE = ("Das Modell zeigt die Elektroporation und das Ablösen eines Öltropfens durch Seife. Drei weitere Beobachtungen gibt es teilweise wieder. "
        "Die Haftung geladener Membranen durch Calcium fehlt. Im <a href='#oleat'>Schwerpunkt zu DMPC und Oleat</a> "
        "verfolgen wir, wann aus Wasserbrücken anhaltende Öffnungen entstehen. "
        "Die <a href='#bridge3d'>3D-Ansicht</a> zeigt zwei Verläufe derselben Brücke. "
        "Die <a href='#mischungsreihe'>Mischungsreihe</a> vergleicht vier Oleatanteile.")
KPIS = [("59,4 Å²", "Fläche je DMPC bei 37 °C, gemessen 60,6 ± 0,5 bei 30 °C"), ("0,33 → 0,72 V", "zwischen diesen Modellspannungen öffnet sich eine Pore"),
        ("28–32 / 9–10", "von 32 Peptiden an der geladenen bzw. neutralen Membran gebunden"), ("6 von 8", "DMPC-Schichten mit vier Oleaten je Lipid bis Schritt 500 000 geöffnet")]
PLAN = [
    ("x1", "pH-Schalter einer Fettsäure", "Ölsäure trennt sich im Sauren als Öl ab, bildet zwischen pH 7 und 9 Doppelschichten aus Säure und Seife und im Basischen Mizellen.",
     "Eine vorgelegte Schicht wird ohne Ladung zu Öl, bleibt bei 25 bis 75 % Ladung geschlossen und zerfällt bei 100 % zu Mizellen. "
     "Aus verteiltem Start entsteht in 26 µs keine Doppelschicht.", "part"),
    ("x2", "Elektroporation", "Über einer kritischen Spannung öffnet sich eine Pore, Ionen fließen, die Pore schließt sich.",
     "Dicht bis 0,33 V. Bei 0,72 und 1,06 V Pore, Entladung in 0,3 µs, Verschluss. Die Volt-Werte gelten nur im Modell.", "ok"),
    ("x3", "Antimikrobielles Peptid", "Pexiganan bindet an geladene Bakterienmembranen stärker als an neutrale und bildet Poren.",
     "Auf DMPC/DMPG binden 28 und 32 von 32 Peptiden, auf DMPC 9 und 10. Keine Pore in 20 µs.", "part"),
    ("x4", "Detergens löst die Membran", "Detergens lagert sich ein; über der Sättigung zerfällt die Membran zu gemischten Mizellen.",
     "Bei vier Oleaten pro DMPC öffnen sich sechs von acht Schichten in 500 000 Schritten. Mit Lyso-PC und C12E6 bleiben die Schichten im kürzeren Test geschlossen. Mit freiem Rand wird aus dem Vesikel mit steigendem Anteil eine offene Scheibe und bei "
     "4 je Lipid reißt sie zu Bändern, Ringen und Strängen auf. Getrennte Mizellen entstehen nur aus verteiltem Start.", "part"),
    ("x5", "Seife im Sauren", "Geladene Seife hebt Öl von der Oberfläche. Im Sauren ist sie ungeladen, löst sich im Öl und wäscht nicht.",
     "Oleat im Öl hebt den Tropfen in 0,13 µs von der polaren Oberfläche, Ölsäure nicht. Aus dem Wasser heraus keine Ablösung in 10 µs.", "ok"),
    ("x6", "Calcium und geladene Membranen", "Calcium lässt Vesikel aus Phosphatidylserin haften und verschmelzen, Natrium nicht.",
     "Keine Haftung. Mit Calcium bleibt das Vesikel aber bei 2,6 bis 3,0 nm, mit Natrium entfernt es sich auf 6,5 nm.", "dev"),
]
H2 = {
    0: "22 Wasser-Paare stehen auf Messwerten; DMPC liegt bei 59,4 Å² je Lipid",
    1: "Öl ohne Ladung, geschlossene Schicht bei 25 bis 75 %, Mizellen bei voller Ladung",
    2: "Dicht bis 0,33 V, darüber Pore, Entladung und Verschluss",
    3: "Auf der geladenen Membran binden 28 und 32 von 32 Peptiden, auf der neutralen 9 und 10",
    4: "Ohne freien Rand kann die Schicht mit Oleat aufreißen. Mit Rand entstehen bei vier Detergensmolekülen je Lipid Bänder, Ringe und Stränge.",
    5: "Oleat im Öl hebt den Tropfen von der polaren Oberfläche, Ölsäure nicht",
    6: "Calcium hält das Vesikel näher als Natrium, aber es haftet nicht",
    7: "Zwei Befunde stehen, drei zum Teil, einer weicht ab",
}
BRIDGES = (
    "<p>Ein Wasserpfad durch den Membrankern kann sich innerhalb weniger hundert Schritte wieder schließen. "
    "Dann rücken die unpolaren Ketten in die Lücke. Bleiben Wasser und polare Köpfe in der Mitte, "
    "weichen die Ketten seitlich aus und ein wassergefüllter Rand kann entstehen.</p>"
    "<p>Wir haben 21 Wasserbrücken aus elf Läufen jeweils viermal von denselben Teilchenpositionen aus weiterverfolgt. "
    "Jede Wiederholung begann mit neuen Geschwindigkeiten und Zufallskräften. Ohne Eingriff öffnete sich die Membran "
    "in 27 von 84 Fällen am Ort der Brücke. Bei vier Startbildern kamen beide Verläufe vor. "
    "Selbst eine Brücke mit sechs polaren Köpfen führte in allen vier Neustarts zu einer Öffnung, eine mit zwölf Köpfen in keinem. "
    "Für eine lokale Öffnung musste die erste leere Rasterzelle innerhalb von 3,55 nm um den Startort liegen "
    "und der Lochanteil bei zehn aufeinanderfolgenden Messungen im Abstand von 1 000 Schritten über 1 % bleiben.</p>")

PULSE = (
    "<p>Ein lokales Kraftfeld zog die geladenen Oleatköpfe zum Ort der Brücke oder drängte sie weg. Es war nur während der ersten 500 von "
    "16 000 Schritten aktiv. Das Diagramm zeigt die mittlere Wasserbelegung der 84 Wiederholungen je Variante bei einer vorhandenen Brücke.</p>"
    "<p>Beim Heranziehen entstanden 18 zusätzliche lokale Öffnungen. In 12 der 45 lokalen Fälle war der Wasserpfad zwischendurch "
    "nicht mehr nachweisbar. Beim Verdrängen entfielen acht Öffnungen und eine kam hinzu. Der Effekt des Verdrängens ist unsicherer. "
    "Viele Wiederholungen teilen sich denselben Ursprungslauf. Bei Anziehung öffnete sich eine weitere Stelle außerhalb des Suchradius. "
    "Zwei Läufe ohne Eingriff und einer mit Verdrängung endeten über 1 %, ohne die geforderte Dauer zu erreichen.</p>"
    "<p>Beim früheren Start ohne Wasserpfad gab es mit Anziehung eine einzige lokale Öffnung. Deren erste leere Rasterzelle lag 2,12 nm vom Zentrum entfernt. "
    "Begrenzt man die Zuordnung auf den Kraftradius von 1,77 nm, entfallen dieser Fall und eine der 45 Öffnungen bei vorhandener Brücke.</p>"
    "<p>Die Position der Oleatköpfe beeinflusst den Verlauf. Wasser, Natriumionen und Ketten ordnen sich dabei gemeinsam um. "
    "Aus der Zahl der Köpfe allein lässt sich keine allgemeine Schwelle für das Aufreißen ableiten.</p>")

OLEATE = (
    "<p><b>Vier der sechs Risse entstehen erst nach dem früheren Laufende.</b> Alle sechs Öffnungen bleiben bis zum Schluss bestehen. "
    "Zwischen 31 und 41 % der Rasterzellen sind dann leer. Jeweils alle 2 666 Moleküle bilden weiterhin ein zusammenhängendes Aggregat.</p>"
    "<p>In den zwei Bildern vor jeder Öffnung liegen durchgehende Wasserpfade höchstens 1,7 nm vom späteren Lochzentrum entfernt. "
    "Bei den Startwerten 6 und 7 verschwinden alle sieben beobachteten Wasserbrücken bis zum nächsten Bild wieder. "
    "Während das Loch wächst, liegt der Oleatanteil am Rand im Median bei 87,4 %, außerhalb bei 79,5 %. Was den ersten Defekt auslöst, bleibt offen.</p>"
    "<p>In einem Vergleich mit gleichem Startwert stimmen die Koordinaten auf der GPU nur vor der Energieminimierung exakt überein. "
    "Kleine Abweichungen wachsen rasch. Eine Öffnung entsteht auch bei festgehaltener Fläche.</p>")

NOTE = {
    0: ("<h3>Was die Verankerung ändert</h3>"
        "<p><b>Größe der Korrektur.</b> Das Modell lag vor der Korrektur bei allen neun Stoffen innerhalb von −0,08 bis +0,04 je Oberflächensegment an der Messung. Auf das Bead "
        "umgerechnet sind das 0,08 bis 0,61 in χ, in der Abstoßung 0,3 bis 2,2 k<sub>B</sub>T je r<sub>c</sub>. Alkyl-Beads werden gegen Wasser etwas abstoßender (Ethan 41,9 → 43,0), "
        "Alkohole, Ether und das Ethylenoxid etwas wasserfreundlicher (Ethylenoxid 26,3 → 24,2).</p>"
        "<p><b>Prüfmoleküle.</b> Toluol, 1,4-Dioxan und Dimethylether sind nicht eingegangen. Ihr Fehler je Segment (+0,02, −0,03, −0,05) ist so groß wie der der verankerten Stoffe "
        "vor der Korrektur. So groß ist demnach der Fehler, mit dem bei den nicht verankerten Fragmenten zu rechnen ist.</p>"
        "<p><b>Membranen.</b> DMPC hat mit AA_C08 59,4 Å² je Lipid, mit dem Vorgänger AA_C07 waren es 60,5 Å². Die Verankerung hat die Fläche also um 2 % unter den Messwert von "
        "60,6 ± 0,5 Å² (30 °C) geschoben; nachgestellt wurde nichts. Die Läufe stehen bei 37 °C, wo die Messreihe von Kučerka u. a. (2011: 59,9 Å² bei 30 °C, 63,3 Å² bei 50 °C) "
        "etwa 61 Å² erwarten lässt. Der Kopf-Kopf-Abstand ist mit 37,8 Å um 7 % größer als gemessen (35,3 Å). Die Kettenschicht ist mit 30,3 gegen 25,4 Å deutlich dicker; die beiden "
        "Größen sind aber nicht gleich definiert (Halbwertsbreite der Ketten-Beads gegen Volumen der Kohlenwasserstoff-Ketten je Fläche). Kein Lipid wechselt in 7 µs die Seite, "
        "was zur gemessenen Halbwertszeit von Stunden passt (Marquardt u. a. 2017, an DPPC).</p>"
        "<p><b>Ohne Vergleichswert.</b> DMPE ist bei 37 °C in Wirklichkeit im Gel-Zustand, das Modell zeigt eine flüssige Schicht mit 62,6 Å². Für flüssiges DMPS fand sich keine "
        "gemessene Fläche; die Werte für DOPS (65,3 Å²) und POPS (62,7 Å²) liegen unter den 67,7 Å² des Modells. Mit Calcium sinkt die Fläche im Modell auf 63,2 Å².</p>"),
    1: ("<h3>Die Phasenfolge stimmt, wenn die Schicht vorgelegt ist</h3>"
        "<p><b>Messung.</b> Ölsäure in Wasser bildet unter pH 7 Öl, zwischen pH 7 und 9 Doppelschichten aus Säure und Seife im Verhältnis 1:1 bis 1:3, um pH 9 Doppelschichten neben "
        "Mizellen und darüber nur Mizellen (Cistola u. a. 1988).</p>"
        "<p><b>Modell, Start als Schicht.</b> Ohne Ladung zieht sich die Schicht in 10 µs von 25 auf 8 nm Kantenlänge zu einer dicken Ölschicht zusammen; 90 % der Säureköpfe "
        "liegen ohne Wasser im Innern. Bei 25, 50 und 75 % Ladung bleibt eine geschlossene Schicht mit 18, 32 und 39 Å² je Molekül. Bei 100 % zerfällt sie "
        "in beiden Läufen. Im ursprünglichen Lauf bleiben zehn Aggregate, in der Wiederholung vier. 50 und 75 % Ladung entsprechen dem gemessenen Verhältnis von 1:1 bis 1:3.</p>"
        "<p><b>Modell, verteilter Start.</b> Ohne Ladung entstehen zwei Öltropfen. Mit Ladung bilden sich Mizellen, die mit steigender Ladung kleiner werden (im Mittel 88, 50, 34 "
        "und 25 Moleküle bei 25, 50, 75 und 100 %). Eine Doppelschicht oder ein Vesikel entsteht in 26 µs nicht; das größte Aggregat hat bei 25 % 204 Moleküle.</p>"
        "<p><b>Einordnung.</b> Bei 25 bis 75 % führen die beiden Startpunkte zu verschiedenen Endzuständen. Welcher im Modell der stabile ist, entscheiden diese Läufe nicht. "
        "Bei 25 % ist die Schicht mit 18 Å² je Molekül und 5,6 nm Dicke zudem eher ein Ölfilm mit geladenem Rand als eine Doppelschicht: 69 % der Säureköpfe sitzen im Innern.</p>"),
    2: ("<h3>Eine Schwelle, eine Pore, ein Verschluss</h3>"
        "<p><b>Modell.</b> Mit 25, 75 und 200 zusätzlichen Ionenpaaren (0,05, 0,14 und 0,33 V) durchquert in 10 µs kein einziges Ion die Membran. Mit 400 Paaren (am Start hochgerechnet 0,72 V) "
        "öffnet sich nach 0,14 µs eine Pore; 290 Ionen fließen in 0,3 µs hindurch, dann schließt sie sich bei einem Rest von 139 Ladungen (0,23 V). Mit 600 Paaren (hochgerechnet 1,06 V) fließen "
        "535 Ionen, der Rest sind 96 Ladungen (0,16 V). Die Membran ist danach wieder dicht.</p>"
        "<p><b>Born-Term.</b> Ohne ihn ist die Membran nicht dicht: Schon ohne Ungleichgewicht durchqueren 38 Ionen die Schicht, und ein Überschuss von 218 Ladungen sickert in "
        "10 µs stetig auf 37 ab, ohne Sprung. Die Energie, die ein Ion beim Übergang aus Wasser in die Kettenschicht aufbringen muss, macht die Membran erst zum Isolator.</p>"
        "<p><b>Messung.</b> Planare POPC-Membranen brechen bei Rechteckpulsen von 10 µs bis 10 s zwischen etwa 0,1 und 0,45 V durch (Troiano u. a. 1998), bei Spannungsrampen bei "
        "0,54 bis 0,76 V (Maček Lebar u. a. 2021). Die Schwelle des Modells zwischen 0,33 und 0,72 V liegt in diesem Bereich.</p>"
        "<p><b>Vorbehalt.</b> Die Volt-Werte sind mit der Permittivität von Wasser im ganzen Kasten gerechnet, so wie die Ewald-Summe sie ansetzt. Daraus folgt eine Kapazität von "
        "etwa 15 µF/cm² (1,5 bis 1,9 mV je Elementarladung auf 638 nm², im Mittel 1,67). An einer planaren POPC-Membran wurden 0,51 µF/cm² gemessen. Für dieselbe Spannung braucht das DMPC-Modell also etwa die 30-fache Ladung pro Fläche. "
        "Die Übereinstimmung in Volt ist deshalb kein Beleg, die Abfolge aus Schwelle, Pore, Entladung und Verschluss dagegen schon.</p>"),
    3: ("<h3>Die Ladung der Membran entscheidet über die Bindung</h3>"
        "<p><b>Modell.</b> An die Membran mit einem Viertel DMPG binden im Mittel der zweiten Laufhälfte 27,9 und 31,8 der 32 Peptide, die Hälfte davon schon nach 0,4 bis 0,6 µs. "
        "An reines DMPC binden 8,8 und 9,9; die übrigen lagern sich im Wasser zu Bündeln zusammen. Das Verhältnis ist in beiden Laufpaaren etwa drei zu eins.</p>"
        "<p><b>Lage.</b> Von den gebundenen Peptiden sitzen auf DMPC/DMPG 25 und 27 in der Kopfgruppenschicht, bei 19 und 22 reicht ein Bead bis auf 0,6 nm an die Membranmitte. "
        "Ein Loch entsteht in keinem Lauf, der Lochanteil bleibt null.</p>"
        "<p><b>Messung.</b> Anionische Lipide treiben die Bindung von Pexiganan, die Helix liegt nahe der Oberfläche (Gottler und Ramamoorthy 2009). Bei 1 bis 5 Mol-% Peptid in "
        "POPC passen die NMR-Daten zu einer toroidalen Pore (Hallock u. a. 2003). Die Läufe stehen mit 32 Peptiden auf 2128 Lipide bei 1,5 Mol-%.</p>"
        "<p><b>Einordnung.</b> Die Auswahl nach Ladung zeigt das Modell deutlich. Die Pore zeigt es in 20 µs nicht. Ob das an der Zeit, an der als starre Helix gebauten Kette oder an "
        "den Abstoßungen liegt, trennen diese Läufe nicht. Die Peptide reichen im Modell tiefer in die Schicht, als die Messung für die Lage an der Oberfläche angibt.</p>"),
    4: ("<h3>Mit Oleat kann auch eine Schicht ohne freien Rand aufreißen</h3>"
        "<p><b>Modell.</b> Mit Lyso-PC bleibt die Schicht von 0,5 bis 4 Molekülen je Lipid geschlossen; die Fläche je Molekül sinkt von 52 auf 45 Å², die Kettenschicht von 2,9 auf "
        "2,4 nm. Bei C12E6 bleibt die Schicht von R = 1 bis 4 im Endbild geschlossen (bei R = 4 kurz ein Lochanteil von 0,5 %). Mit Oleat bleibt die Schicht bei R = 1 und 2 geschlossen. Bei R = 4 bildet sich "
        "im ursprünglichen Lauf ein Netz aus Strängen. In der Draufsicht bleiben am Ende 41 % der Rasterzellen frei von Ketten-Beads. Bei der Wiederholung mit demselben "
        "Startwert und zwei weiteren Startwerten bleibt der Anteil an allen 150 Messzeitpunkten null. Die längeren Nachversuche unten zeigen, wie stark die Verläufe streuen.</p>"
        "<p><b>Aus dem Wasser.</b> C12E6 allein bildet sieben Mizellen mit 48 bis 180 Molekülen. Von 3200 Lyso-PC um eine DMPC-Membran nimmt die Membran in "
        "20 µs etwa 180 auf, der Rest bildet 45 Mizellen mit 31 bis 127 Molekülen. Beide Stoffe verhalten sich also als Amphiphile.</p>"
        "<p><b>Messung.</b> Nach dem Drei-Stufen-Modell (Lichtenberg u. a. 2013) sättigt sich die Membran bei R<sub>sat</sub> und ist bei R<sub>sol</sub> ganz zu gemischten Mizellen "
        "aufgelöst. Für C12E8 mit Phospholipidvesikeln liegen die effektiven Verhältnisse bei 0,66 und 2,2 mol/mol (<a href='https://doi.org/10.1021/bi00492a022'>Levy u. a. 1990</a>). Bilder aus dem Kryo-Elektronenmikroskop zeigen für C12E8 mit Lecithin bei "
        "mittlerem Tensidanteil zylindrische Mizellen neben Schichten und über etwa 70 Mol-% Tensid nur noch Mizellen (<a href='https://doi.org/10.1016/0021-9797(91)90129-V'>Edwards und Almgren 1991</a>).</p>"
        "<p>Für C12E6 an POPC-Vesikeln bei 25 °C wurden 1,45 ± 0,07 bis zur Sättigung und 5,0 ± 0,4 Moleküle je Lipid bis zur vollständigen Auflösung gemessen "
        "(<a href='https://doi.org/10.1016/0009-2614(95)00139-U'>Heerklotz u. a. 1995</a>). R = 4 liegt dort dazwischen. Die Rechnung verwendet DMPC bei 37 °C und eine vorgemischte Schicht.</p>"
        "<p><b>Einordnung.</b> Bei R = 4 zerfällt keine der drei periodischen Schichten im ursprünglichen Lauf in einzelne Mizellen. "
        "Mit freiem Rand geht die Schicht zwischen R = 2 und 4 (Oleat zwischen 1 und 2) in Bänder, Ringe und Stränge über. "
        "Langgestreckte Mizellen zwischen Schicht und kleiner Mizelle kennt auch die Messung. Der letzte Schritt fehlt: Die Stränge trennen sich in 13 µs nicht in einzelne Mizellen. Dass getrennte "
        "gemischte Mizellen im Modell bestehen können, zeigt der verteilte Start. Welcher der beiden Zustände im Modell der stabile ist, entscheiden die Läufe nicht.</p>"),
    5: ("<h3>Gewaschen wird von innen</h3>"
        "<p><b>Oberflächen.</b> Ohne Zusatz steht der Tropfen auf der polaren Oberfläche mit 138°, auf der Ester-Oberfläche mit 94° und auf der unpolaren mit 56° (Winkel durch "
        "das Öl). Je unpolarer die Oberfläche, desto breiter liegt das Öl auf.</p>"
        "<p><b>Seife im Wasser.</b> Oleat oder Ölsäure, im Wasser vorgelegt, ändern die Winkel in 10 µs um weniger als 8°. Vom Oleat sitzen 12 bis 16 % am Tropfen, über 80 % "
        "bleiben im Wasser; kein Tropfen löst sich.</p>"
        "<p><b>Seife im Öl.</b> Ist Oleat im Tropfen gelöst, hebt der Tropfen nach 0,13 µs von der polaren Oberfläche ab und kehrt nicht zurück. Auf der Ester-Oberfläche steigt der "
        "Winkel von 94 auf 109°, der Tropfen bleibt. Ölsäure im Tropfen hebt ihn nicht ab (148° auf der polaren, 95° auf der Ester-Oberfläche).</p>"
        "<p><b>Messung.</b> Für die Ablösung von Öl von Glas sind drei Stufen beschrieben: Die Grenzflächenspannung sinkt, Wasser dringt an der Kontaktlinie ein, der Tropfen "
        "schnürt sich ab (Kolev u. a. 2003). Gemessene Kontaktwinkel von Alkan unter Wasser auf Glas mit und ohne Seife fanden sich nicht.</p>"
        "<p><b>Einordnung.</b> Der Unterschied zwischen geladener Seife und ungeladener Säure ist im Modell klar, ebenso die Reihenfolge der Oberflächen. Dass Seife aus dem Wasser "
        "in 10 µs nicht wirkt, kann eine Frage der Zeit sein: Nur ein Sechstel hat den Tropfen erreicht. Zahlen zum Vergleich gibt es nicht; der Befund ist qualitativ.</p>"),
    6: ("<h3>Calcium schirmt ab, bindet aber nicht</h3>"
        "<p><b>Modell.</b> Das Vesikel startet 0,8 bis 0,9 nm unter der Membran. Mit Calcium als Gegenion liegt der Abstand im Mittel der zweiten Laufhälfte bei 2,6 nm, mit "
        "zusätzlichen 50 mM CaCl<sub>2</sub> bei 3,0 nm, mit Natrium bei 6,5 nm. Solange die Lipide festgehalten sind, sitzen bis zu 43 Calcium-Ionen zwischen beiden Oberflächen, "
        "mit Natrium bis zu 54. Tausend Schritte nach dem Loslassen sind es weniger als zehn, am Ende keines. In keinem Lauf berühren sich Ketten, kein Stiel entsteht.</p>"
        "<p><b>Vesikel.</b> Alle drei Vesikel bleiben geschlossen, werden aber oval (Achsenverhältnis 0,58 bis 0,66). 4 bis 5 % der Füllung liegen außerhalb der äußeren Köpfe, in "
        "allen drei Läufen gleich; ob das ein Leck ist oder eine Folge der ovalen Form, trennt die Messgröße nicht.</p>"
        "<p><b>Messung.</b> PS-Vesikel verschmelzen ab 1,2 bis 2,4 mM Calcium (Wilschut u. a. 1980). Zwischen zwei Membranen bildet sich ein wasserfreier Komplex aus einem Calcium "
        "auf zwei PS (Portis u. a. 1979). Calcium bindet an PS mit 12 l/mol, Natrium mit 0,6 l/mol (McLaughlin u. a. 1981, Eisenberg u. a. 1979).</p>"
        "<p><b>Einordnung.</b> Das Modell zeigt die Richtung: Das zweiwertige Ion schirmt die Abstoßung zweier negativer Oberflächen stärker ab. Die Haftung zeigt es nicht. "
        "Warum, zeigt die Auswertung unter der Tabelle: Das Calcium des Modells bildet eine diffuse Schicht und bindet nicht stärker an die Köpfe als Natrium.</p>"),
    7: ("<h3>Was daraus für die Methode folgt</h3>"
        "<p>Die Verankerung an Messwerten gegen Wasser ist eine Regel ohne freien Parameter und ändert 22 Paare. Sie hat keinen der sechs Befunde umgekehrt, aber zwei Dinge "
        "verschoben: DMPC liegt jetzt 2 % unter statt auf der gemessenen Fläche, und mit 200 zusätzlichen Ionenpaaren, bei denen sich mit den früheren Sätzen eine Pore öffnete, bleibt die Membran jetzt dicht.</p>"
        "<p>Die beiden Abweichungen des ersten Durchgangs haben sich als verschieden erwiesen. Beim Detergens lag ein Teil am Aufbau: Eine periodische Schicht hat keinen Rand; "
        "mit Rand erscheint die Formfolge vom Vesikel bis zu Bändern und Strängen, nur die Trennung in einzelne Mizellen bleibt aus. Beim Calcium fehlt dem Ion die Vorliebe für das Phosphat über "
        "seine Ladung hinaus. Das ist ein Paar des Partikelsatzes, das sich an einer Messung verankern ließe; der geordnete, wasserfreie Komplex dahinter liegt außerhalb dessen, "
        "was das Modell darstellt.</p>"),
}
LIMITS = [
    ["Stimmen die Wasser-Paare?", "Neun Stoffe verankert, drei geprüft: Fehler der Prüfmoleküle +0,02 bis −0,05 je Segment.",
     "Gesichert für Alkyl, Alken, Aromat, Alkohol, Ester, Amid, Ether. Amine, Carbonsäure, Phenol, Thiol, Imidazol und Phosphat bleiben reines Modell."],
    ["Stimmt die DMPC-Membran?", "59,4 Å² je Lipid, Kopf-Kopf 37,8 Å, kein Seitenwechsel.",
     "Fläche 2 % unter der Messung bei 30 °C, etwa 3 % unter dem Wert, den die Messreihe bei 37 °C erwarten lässt. Die Schicht ist etwas zu dick."],
    ["Stimmen die anderen Membranen?", "DMPC/DMPG 60,1 Å², DMPE 62,6 Å², DMPS 67,7 Å² (Na⁺) und 63,2 Å² (Ca²⁺).",
     "Kein direkter Messwert. DMPE ist bei 37 °C in Wirklichkeit ein Gel; den Gel-Zustand zeigt das Modell nicht."],
    ["Bildet Ölsäure bei mittlerem pH Doppelschichten?", "Eine vorgelegte Schicht bleibt bei 25 bis 75 % Ladung geschlossen; aus verteiltem Start entstehen Mizellen.",
     "Die Phasenfolge stimmt mit der Messung. Welcher Zustand im Modell der stabile ist, ist offen: zwei Startpunkte, zwei Endzustände."],
    ["Bei welcher Spannung reißt die Membran?", "Zwischen 0,33 und 0,72 V im Modell; gemessen 0,1 bis 0,76 V je nach Pulsform.",
     "Die Abfolge stimmt. Mit einheitlicher Wasserpermittivität ergibt die Ewald-Summe rund 15 µF/cm². Mit lokalen Permittivitäten schätzen wir für DMPC 1,39 und 1,52 µF/cm². Der POPC-Vergleichswert beträgt 0,51 µF/cm²."],
    ["Wählt das Peptid die geladene Membran?", "28 und 32 gegen 9 und 10 von 32 gebunden.", "Gesichert in zwei Läufen je Membran."],
    ["Bildet das Peptid Poren?", "Nein, in 20 µs bei 1,5 Mol-%.", "Abweichung vom Labor. Ursache offen (Zeit, starre Helix, Abstoßungen)."],
    ["Löst Detergens die Membran auf?", "Schicht ohne Rand: nur Oleat öffnet sie. Mit freiem Rand bei allen drei Detergenzien: Vesikel, dann offene Scheibe, bei vier je Lipid "
     "Bänder, Ringe und Stränge.",
     "Zum Teil. Die Formfolge passt zu den Bildern für C12E8 (zylindrische Mizellen neben Schichten). Der Zerfall in einzelne Mizellen bleibt in 13 µs aus; aus verteiltem "
     "Start können sie entstehen."],
    ["Wäscht Seife nur geladen?", "Oleat im Öl löst den Tropfen von der polaren Oberfläche, Ölsäure nicht.",
     "Qualitativ gesichert. Aus dem Wasser heraus keine Wirkung in 10 µs; kein gemessener Kontaktwinkel zum Vergleich."],
    ["Lässt Calcium PS-Membranen haften?", "Nein. Abstand 2,6 bis 3,0 nm mit Calcium, 6,5 nm mit Natrium. Beide Ionen bilden eine diffuse Schicht ohne Bindung.",
     "Abweichung. Die Richtung stimmt, die Bindung fehlt: Im Modell bindet Calcium nicht stärker als Natrium, gemessen zwanzigmal stärker. Das Paar Calcium–Phosphat ließe sich an "
     "der gemessenen Konstante verankern; der kristalline, wasserfreie Komplex aus Calcium und zwei PS bliebe auch dann außerhalb des Modells."],
    ["Wie sicher sind die Zahlen?", "Viele Einzelversuche, zwei Starts je Peptidsystem und acht je Mischung in der Oleatreihe.",
     "Einzelversuche zeigen die Streuung zwischen Läufen nicht. Neustarts von derselben Wasserbrücke sind statistisch abhängig. Zeiten sind Größenordnungen."],
]
NOTE_BIND = (
    "<p><b>Befund.</b> Beide Ionen folgen im Modell der diffusen Schicht ohne Bindung. Näher als 0,5 nm an der Phosphat-Ebene ist die Schicht des Modells sogar breiter als die "
    "Theorie; dort sind die Ladungen des Modells Wolken von 0,3 nm Breite, und die Oberfläche ist nicht glatt. Mit der gemessenen Konstante von 12 l/mol wären 94 % der "
    "Lipidladung schon an der Oberfläche durch gebundenes Calcium ausgeglichen. Das Modell erreicht diesen Wert erst 1,05 nm davor.</p>"
    "<p><b>Calcium gegen Natrium.</b> Liest man die Kurven wie die Messung, ergibt sich für Calcium je nach Lage der Bezugsebene (0,3 bis 0,8 nm) eine scheinbare Konstante von "
    "0,3 bis 5 l/mol, für Natrium von 0,8 bis 9 l/mol. Der Absolutwert hängt also an der Ebene und ist nicht belastbar. Belastbar ist das Verhältnis: Im Modell bindet Calcium "
    "nicht stärker als Natrium, gemessen bindet es zwanzigmal stärker (12 gegen 0,6 l/mol).</p>"
    "<p><b>Lage der Ionen.</b> 76 % der Calcium-Ionen liegen innerhalb von r<sub>c</sub> an einem Phosphat, im Mittel an 1,7 Phosphaten zugleich (Natrium: 63 %, an 1,5). Calcium "
    "sitzt also an den Köpfen und verbindet dort schon Lipide derselben Schicht. Eine Brücke zur gegenüberliegenden Membran bringt ihm nichts, was es nicht schon hat.</p>"
    "<p><b>Einordnung.</b> Das Calcium des Modells ist ein Wasser-Bead mit zwei Ladungen. Es schirmt ab, wie es die Theorie der diffusen Schicht verlangt, hat aber über die "
    "Ladung hinaus keine Vorliebe für das Phosphat; die gemessene Bindung ist genau diese Vorliebe. Sie ließe sich nach fester Regel nachtragen, indem das Paar "
    "Calcium–Phosphat an der gemessenen Konstante verankert wird. Ob daraus Haftung folgt, ist offen: Im Labor geht die Haftung mit einem kristallinen, wasserfreien Komplex "
    "einher, der erst bei etwa 155 °C schmilzt (Hauser und Shipley 1984). Einen geordneten Zustand der Lipide zeigt das Modell auch dort nicht, wo er gemessen ist (DMPE bei "
    "37 °C, Abschnitt 0).</p>")
