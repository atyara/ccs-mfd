"""Texts of the result page of 2026-12-10 (tools/export_x.py). Written after the numbers were seen."""

TITLE = "Sechs Experimente mit dem COSMO-Partikelsatz"
SEARCH = ("Ergebnisseite zu sechs Molekular-Fragment-Dynamik-Simulationen (MFD/DPD) mit dem Partikelsatz AA_C04 und einer Rust/CUDA-Engine: pH-Schalter einer Fettsäure, "
          "Elektroporation, antimikrobielles Peptid, Detergens und Membran, Seife und Öltropfen, Calcium und Vesikel. Übersichtstabelle mit Urteilen, Diagramme, Tabellen und "
          "drehbare 3D-Ansichten jedes Laufs mit Zeitregler.")
H1 = "Elektroporation und der Wascheffekt der Seife treten im Modell auf, drei Erscheinungen zum Teil, die Haftung durch Calcium nicht"
LEDE = ("Gerechnet mit dem überarbeiteten Verfahren: Abstoßungen aus COSMO-SAC (Satz AA_C04), Bead-Volumen 68,8 Å³, Bindungslängen aus der Geometrie, Ewald-Summe und "
        "Born-Term mit lokaler Permittivität. Kein Parameter wurde für diese Experimente angepasst. Nachtrag: Die drei Lücken des Partikelsatzes, die sich dabei gezeigt haben, "
        "sind in Abschnitt 8 untersucht. Mit dem neuen Satz AA_C07 wird C12E6 zum Tensid, und die halb geladene Fettsäure hält als Doppelschicht. Der Serin-Kopf bleibt zu breit, und Calcium lässt im Modell nichts haften.")
KPIS = [("0,18 → 0,39 V", "zwischen diesen Modell-Spannungen öffnet sich die Pore"), ("30 / 12", "von 32 Peptiden gebunden: geladene / neutrale Membran"),
        ("0,3 µs", "bis der Öltropfen mit Oleat von der polaren Oberfläche abhebt"), ("53", "Läufe mit 0,2 bis 1 Million Beads und 7 bis 26 µs")]
JUMP = {1: "1 pH-Schalter", 2: "2 Elektroporation", 3: "3 Peptid", 4: "4 Detergens", 5: "5 Seife", 6: "6 Calcium", 7: "7 Neue Bausteine", 8: "8 Nachtrag: drei Lücken"}
PLAN = [
    ("x1", "pH-Schalter einer Fettsäure", "Ölsäure trennt sich im Sauren als Öl ab, bildet nahe dem pK_a Vesikel und im Basischen Mizellen.",
     "Öltropfen ohne Ladung, Mizellen mit voller Ladung, dazwischen stetig kleinere Aggregate. Kein Vesikel bei 50 % Ladung; dafür war das System zu klein (Abschnitt 8).", "part"),
    ("x2", "Elektroporation", "Über einer kritischen Spannung öffnet sich eine Pore mit Kopfgruppen am Rand, Ionen fließen, die Pore schließt sich.",
     "Dicht bis 0,18 V, ab 0,39 V Pore, Entladung und Verschluss. Die Volt-Werte gelten nur im Modell.", "ok"),
    ("x3", "Antimikrobielles Peptid", "Pexiganan bindet an geladene Bakterienmembranen stärker als an neutrale und bildet Poren.",
     "Auf DMPC/DMPG binden 28 und 32 von 32 Peptiden, auf DMPC 11 und 12. Keine Pore in 20 µs.", "part"),
    ("x4", "Detergens löst die Membran", "Detergens lagert sich ein; über der Sättigung zerfällt die Membran zu gemischten Mizellen.",
     "Lyso-PC und Oleat: geschlossen, dann Löcher, dann ein Netz. Keine freien Mizellen in 10 µs. C12E6 wirkt als Öl.", "part"),
    ("x5", "Seife im Sauren", "Geladene Seife hebt Öl von der Oberfläche. Im Sauren ist sie ungeladen, löst sich im Öl und wäscht nicht.",
     "Oleat im Öl hebt den Tropfen in 0,3 µs von der polaren Oberfläche, Ölsäure nicht. Aus dem Wasser heraus keine Wirkung in 10 µs.", "ok"),
    ("x6", "Calcium und geladene Membranen", "Calcium lässt Vesikel aus Phosphatidylserin haften und verschmelzen, Natrium nicht.",
     "Keine Haftung, mit keinem der beiden Ionen. Calcium hält das Vesikel aber geschlossen, mit Natrium zerfällt es. Nachgeprüft in Abschnitt 8.", "dev"),
]
FOOTER = ("<h3 style=\"margin-top:0\">Aufbau</h3><ul>"
          "<li>Engine mfd (Rust, CUDA) auf einer RTX A4000. Alle Läufe mit <code>--set data/AA_C04_v68.8.txt --bead-volume 68.8 --bonds geom --elec ewald --born local</code>; "
          "die C12E6-Läufe mit den Sätzen AA_C05 (Dimethylether) und AA_C06 (Ethylenoxid). Jeder Lauf ist ein einzelner Lauf, beim Peptid sind es zwei je Membran.</li>"
          "<li>Neu in der Engine für diese Experimente: gemischte Membranen aus einer Molekülliste, Moleküle im Wasser um eine Membran, ein Ionen-Ungleichgewicht zwischen zwei "
          "Wasserräumen, ein Öltropfen auf einer festen Oberfläche, Peptide aus einer Helix-Vorlage über einer beliebigen Membran, das zweiwertige hydratisierte Ion CaW.</li>"
          "<li>Zeitangaben nach der Umrechnung der Dissertation (ein Schritt etwa 66 ps); sie sind als Größenordnung zu lesen.</li>"
          "<li>Messwerte, die als aus dem Gedächtnis gekennzeichnet sind, habe ich nicht gegen eine Quelle geprüft.</li>"
          "<li>Die früheren Seiten: <a href=\"https://claude.ai/artifact/Kg1eS8xyoBBr6vu8gKdHcF\">MFD-Methode physikalisch nachgeschärft</a> · "
          "<a href=\"https://claude.ai/artifact/GLs6L1VTGBSEQ36LBYVBWH\">Alle Versuche der Arbeit nachgerechnet</a> · "
          "<a href=\"https://claude.ai/artifact/P9SexH4yZXbiq6dumhfrSn\">Vesikel und Mizelle verschmelzen</a> · "
          "<a href=\"https://claude.ai/artifact/DUiyL4YtWScZfRMP3cM9CZ\">DMPC-Membran neu gerechnet</a>.</li></ul>")

SEC = {1: "Experiment 1 · pH-Schalter einer Fettsäure", 2: "Experiment 2 · Elektroporation durch ein Ionen-Ungleichgewicht",
       3: "Experiment 3 · Ein antimikrobielles Peptid und die Ladung der Membran", 4: "Experiment 4 · Ein Detergens löst die Membran auf",
       5: "Experiment 5 · Warum Seife im Sauren nicht wäscht", 6: "Experiment 6 · Calcium und geladene Membranen", 7: "Erweiterung · Neue Bausteine im Partikelsatz",
       8: "Nachtrag · Die drei Lücken des Partikelsatzes"}
H2 = {
    1: "Mit der Ladung werden die Aggregate kleiner, vom Öltropfen bis zur Mizelle. Ein Vesikel entsteht nicht",
    2: "Über einer Schwelle öffnet sich eine Pore, die Membran entlädt sich und schließt sich wieder",
    3: "Das Peptid bindet an die geladene Membran fast vollständig, an die neutrale zu gut einem Drittel. Eine Pore bildet es nicht",
    4: "Lyso-PC und Oleat durchlöchern die Membran ab zwei bis vier Molekülen je Lipid. C12E6 verhält sich im Modell wie ein Öl",
    5: "Geladene Seife am Öl hebt den Tropfen von der Oberfläche, ungeladene Fettsäure nicht",
    6: "Calcium hält das DMPS-Vesikel zusammen, mit Natrium zerfällt es. An der Membran haftet es mit keinem der beiden",
    7: "Die Ethylenoxid-Einheit lässt sich mit denselben Mitteln rechnen, bleibt aber wasserscheuer als gemessen",
    8: "C12E6 wird zum Tensid, die halb geladene Fettsäure hält als Doppelschicht, DMPC trifft die Messung. Der Serin-Kopf bleibt zu breit, und Calcium lässt nichts haften",
}
P = {
    1: ("1500 Moleküle Ölsäure in 249 250 Wasser-Beads (Kasten 26,2 nm, 298 K), davon 0, 25, 50, 75 oder 100 % als Oleat mit Natrium als Gegenion. Der Ladungsanteil steht für den pH: "
        "50 % entspricht dem scheinbaren pK_a in der Doppelschicht. Jeder Anteil zweimal: aus zufällig verteilten Molekülen und aus einem Stück Doppelschicht. 400 000 Schritte, das sind 26 µs."),
    2: ("Membran aus 2010 DMPC (634 nm²) zwischen zwei Wänden, 150 mM NaCl, 310 K. Zusätzlich N Natrium-Ionen in den oberen und N Chlorid-Ionen in den unteren Wasserraum. "
        "Die Wände trennen die beiden Räume, Ionen können nur durch die Membran. 150 000 Schritte, das sind 10 µs."),
    3: ("32 Pexiganan (GIGKFLKKAKKFGKAFVKILKK-NH₂, Ladung +10, als α-Helix mit Federn zwischen den Rückgrat-Beads) in der Wasserschicht über einer Membran aus 2010 Lipiden: "
        "einmal DMPC/DMPG 3:1 als Modell einer Bakterienmembran, einmal reines DMPC als Modell einer Körperzelle. 150 mM NaCl, 310 K, Kasten 25,3 nm, 300 000 Schritte (20 µs), je zwei Läufe."),
    4: ("Doppelschicht aus DMPC und einem Detergens im Verhältnis R (Detergens je Lipid), von Anfang an gemischt und spannungsfrei gehalten, 200 000 Wasser-Beads, 310 K, 150 000 Schritte "
        "(10 µs). Detergenzien: Lyso-PC (ein DMPC ohne die zweite Kette), Oleat und C12E6 mit einem Kopf aus sechs Ether-Beads (siehe unten, neue Bausteine). Dazu zwei Läufe aus dem "
        "Wasser heraus: 3200 Lyso-PC um eine Membran aus 1600 DMPC (20 µs) und 800 C12E6 allein in Wasser (13 µs)."),
    5: ("Halbkugel aus 1500 Dodecan (Radius 6,7 nm) auf einer festen Oberfläche aus fixierten Beads, darüber 200 000 Wasser-Beads, Kasten 22 × 22 × 31 nm, 298 K. Drei Oberflächen und "
        "drei Flüssigkeiten: reines Wasser, 600 Oleat mit Natrium (basisch), 600 Ölsäure (sauer), 150 000 Schritte (10 µs). Weil das Oleat aus dem Wasser den Tropfen in dieser Zeit "
        "kaum erreicht, gibt es eine zweite Reihe, in der die 600 Moleküle am Anfang im Öl gelöst sind (200 000 Schritte, 13 µs), so wie Fettsäure in einem fettigen Schmutz."),
    6: ("Ein Vesikel aus DMPS (Durchmesser 26 nm) 0,6 nm unter einer ebenen DMPS-Membran, ohne Salz, nur mit den Gegenionen Ca²⁺ oder Na⁺, 310 K, Kasten 41 nm, rund eine Million Beads. "
        "Zwei Durchgänge. Im ersten sind Vesikel und Membran mit den Lipidzahlen gebaut, die für DMPC passen (9836 Lipide, 10 µs). Dafür ist DMPS im Modell zu weit: Eine "
        "spannungsfreie DMPS-Doppelschicht braucht 75,3 Å² je Lipid mit Ca²⁺ und 80,3 Å² mit Na⁺ (zwei eigene Läufe mit 2000 Lipiden), DMPC 62,9 Å². Der zweite Durchgang ist mit "
        "diesen Flächen gebaut (8540 Lipide mit Ca²⁺, 8001 mit Na⁺, 7 µs)."),
    7: ("Der Partikelsatz hat keinen Ether. Für Tenside wie C12E6 braucht man die Ethylenoxid-Einheit –CH₂–CH₂–O–. Ich habe sie mit denselben Mitteln wie den ganzen Satz gerechnet "
        "(eigene Sigma-Profile mit PySCF, BP86/def2-TZVP im Leiter, daraus die Abstoßungen mit COSMO-SAC 2010), in drei Varianten: Dimethylether als ganzes Molekül, und die Kettenmitte "
        "als Differenz der Profile von Diglyme und 1,2-Dimethoxyethan, einmal gestreckt und einmal mit der O–C–C–O-Drehung in gauche. Gestreckt ist die Einheit so wasserscheu wie ein "
        "Ester, in gauche fast so wasserfreundlich wie Ethanol. Im Leiter liegt gauche bei 1,2-Dimethoxyethan 5,5 kJ/mol tiefer, so wie man es von Polyethylenoxid in Wasser kennt. "
        "Der Satz AA_C06 nimmt deshalb das gauche-Profil."),
}
P8 = ("Die Experimente oben haben drei Schwächen des Satzes gezeigt: Der Ether ist zu wasserscheu (C12E6 wirkt als Öl), die ungeladene Carboxylgruppe wird in den Ketten vergraben "
      "(kein Vesikel bei 50 % Ladung), und die Kopfgruppe von Phosphatidylserin ist zu breit (keine Haftung durch Calcium). Für jede habe ich die Ursache im Rechenweg des Satzes "
      "gesucht und dort geändert, nicht an einzelnen Abstoßungen. Keine der Änderungen ist an ein Simulationsergebnis angepasst. Der neue Satz heißt AA_C07. Die Abschnitte 1 bis 7 "
      "zeigen weiter die Läufe mit AA_C04 bis AA_C06; neu gerechnet sind nur die Läufe, an denen sich die Lücken gezeigt hatten, und DMPC als Basis. In einem zweiten Durchgang habe ich geprüft, ob die Versuche die Frage überhaupt beantworten können. Zwei konnten es nicht und sind unten neu gestellt; zwei meiner Deutungen habe ich dabei zurückgenommen.")
CAP8B = ("Je ein Lauf. Flächen spannungsfrei bei 310 K. DMPC-Messwert wie auf den früheren Seiten. „Ohne Wasser“: weniger als 15 % der Wasserdichte im Abstand r_c um die Gruppe. "
         "„Neu abgebildet“: Serin-Teil des Kopfes als ein Bead (dritte Zeile der Tabelle oben). Dass gemessenes PS enger ist als PC, zitiere ich aus dem Gedächtnis "
         "(DOPS 65,3 gegen DOPC 72,4 Å², Petrache u. a. 2004).")
CAP8D = ("Periodische Doppelschicht, spannungsfrei gehalten, 200 000 Wasser-Beads, 150 000 Schritte. Fettsäure: 3600 Moleküle Ölsäure und Oleat bei 298 K, Natrium als Gegenion. "
         "Lipide bei 310 K. Je ein Lauf. Bei der ungeladenen Fettsäure zieht sich die Schicht zu einem Ölfilm zusammen, die Fläche hat dann keine Bedeutung.")
CAP8E = ("In den ersten beiden Aufbauten starten die Ionen verteilt im Wasser. Im dritten sind die Lipide die ersten 4000 Schritte festgehalten, bis sich die Ionen an die Köpfe gesetzt haben; "
         "erst dann dürfen sich Vesikel und Membran bewegen. Der zweite Wert des Abstands ist das Mittel über die zweite Hälfte des Laufs; die Läufe mit festgehaltenen Lipiden sind 4 µs lang, die älteren 7 µs.")
CAP8C = ("ln γ∞: natürlicher Logarithmus des Aktivitätskoeffizienten bei unendlicher Verdünnung in Wasser; je höher, desto wasserscheuer. Messwerte: Ondo und Dohnal, Fluid Phase "
         "Equilibria 262 (2007) 121, gelesen im ThermoML-Datensatz des NIST. Die mittlere Abweichung in der Tabelle darüber geht über 14 Messpunkte dieser vier Ether zwischen 288 und 328 K. "
         "Das Modell ändert sich mit der Temperatur kaum, die Messung steigt deutlich.")
X8_CAUSES = [
    ["Ether zu wasserscheu",
     "Das Werkzeug rechnete COSMO-SAC 2010 ohne den Dispersionsterm, den die veröffentlichte Fassung des Modells enthält. Eigene Profile und die der NIST-Datenbank geben für Dimethylether fast denselben Wert (ln γ∞ in Wasser 3,42 gegen 3,67); an den Profilen liegt es nicht.",
     "Dispersionsterm für alle ungeladenen Paare. Er senkt Ether gegen Wasser um 0,56 kT und hebt Alkan gegen Wasser um 0,74 kT.",
     "Hsieh, Lin, Vrabec, Fluid Phase Equilibria 367 (2014) 109, Gl. 9 bis 12 und Tabelle 2. Das Werkzeug gibt die Werte der Tabelle 6 der Arbeit wieder; die Klassen und Parameter der Moleküle stimmen mit denen in den Profil-Dateien des NIST überein."],
    ["Carboxylgruppe in den Ketten vergraben",
     "Jede Abstoßung stammte aus der Mischung mit gleichen Flächenanteilen. Dort bleiben Säure-, Alkohol- oder Amin-Gruppen untereinander gepaart, der Wert beschreibt also den Kontakt in der assoziierten Flüssigkeit. Eine einzelne Gruppe in den Ketten hat diese Partner nicht.",
     "Fragment mit Wasserstoffbrücken-Donor gegen Fragment ohne Wasserstoffbrücken-Fläche: Wert des Donors bei unendlicher Verdünnung. Essigsäure gegen Ethan steigt von 28,1 auf 33,4, Ethanol gegen Ethan von 26,1 auf 35,5.",
     "Dasselbe COSMO-SAC-Modell, anderer Zustand. Die Paarung der Gruppen leisten im Teilchenmodell die Beads selbst, wenn sie sich treffen."],
    ["PS-Kopfgruppe zu breit",
     "Mehrere Anteile, siehe unten. Einer liegt in der Abbildung: Acetat und Methylammonium zählen das α-Kohlenstoffatom des Serins doppelt, der Kopf hat ein Bead mehr als der von PC, obwohl er kleiner ist.",
     "Neuer Baustein Glycin-Zwitterion für den Serin-Teil (α-Kohlenstoff, –NH₃⁺, –COO⁻) als ein Bead mit eigenem Profil. PS hat dann 16 Beads wie DMPC, die Ladung −1 sitzt am Phosphat.",
     "Atombilanz des Kopfes. Das partielle Molvolumen von Glycin in Wasser (43,3 cm³/mol, aus dem Gedächtnis) entspricht 72 Å³, also einem Bead von 68,8 Å³."],
]
X8_ETHERS = [
    ["Diethylether", "298 K", "6,29", "5,66", "4,35"], ["Diethylether", "318 K", "6,21", "5,58", "4,80"],
    ["Tetrahydrofuran", "298 K", "4,14", "3,51", "2,87"], ["Tetrahydrofuran", "318 K", "4,17", "3,54", "3,18"],
    ["1,4-Dioxan", "298 K", "2,92", "2,36", "1,77"], ["1,4-Dioxan", "318 K", "3,03", "2,47", "1,92"],
    ["1,2-Dimethoxyethan (gauche)", "318 K", "3,69", "3,14", "1,98"],
]
X8_ITEMS = [
    ("c12eo6_r2", "C12E6 in DMPC · 2 je Lipid", "geschlossene Doppelschicht, 48,5 Å² je Molekül; die Ether-Beads liegen zwischen Ketten und Phosphat"),
    ("c12eo6_r1", "C12E6 in DMPC · 1 je Lipid", "geschlossene Doppelschicht, 52,2 Å² je Molekül"),
    ("c12eo6_water", "800 C12E6 allein in Wasser", "4 Mizellen mit 105 bis 289 Molekülen, Ether-Beads außen"),
        ("t_ol_050", "Ölsäure, 50 % geladen · periodische Doppelschicht", "geschlossene Doppelschicht, 33,0 Å² je Molekül"),
    ("t_ol_100", "Oleat, 100 % geladen · periodische Doppelschicht", "zerfällt in 9 Mizellen"),
    ("t_ol_000", "Ölsäure, ungeladen · periodische Doppelschicht", "zieht sich zu einem Ölfilm zusammen"),
    ("t_fus_CaW", "DMPS-Vesikel unter DMPS-Membran · Ca²⁺ · Lipide anfangs festgehalten", "Abstand der Oberflächen 0,8 → 3,0 nm in 4 µs"),
    ("t_fus_Ca50", "DMPS-Vesikel unter DMPS-Membran · Ca²⁺ und 50 mM CaCl₂ · Lipide anfangs festgehalten", "Abstand der Oberflächen 0,8 → 2,1 nm in 4 µs"),
    ("t_fus_NaW", "DMPS-Vesikel unter DMPS-Membran · Na⁺ · Lipide anfangs festgehalten", "Abstand der Oberflächen 0,9 → 6,8 nm in 4 µs"),
]
CAP = {
    8: "Der Satz AA_C07 enthält alle drei Änderungen. Die Abbildung von PS aus der Arbeit (Acetat, Methylammonium, Phosphat) bleibt daneben erhalten.",
    1: ("Aggregate: Moleküle mit Kettenkontakt (Abstand unter 1 r_c), ab 10 Molekülen. Wasser um einen Kopf: Wasser-Beads im Abstand r_c, geteilt durch den Wert in reinem Wasser. "
        "Vergraben: Säureköpfe mit weniger als 15 % davon. Na⁺ am Aggregat: Natrium-Beads im Abstand 1,5 r_c um ein Carboxylat."),
    2: ("Schub: Ionen, die innerhalb weniger gespeicherter Zeitpunkte nacheinander die Membran durchqueren. Spannung: aus dem Ladungsprofil des letzten Drittels, gerechnet mit der "
        "Permittivität von Wasser überall, so wie die Ewald-Summe des Modells sie ansetzt. Spannung am Start: Ladung am Start mal 1,63 mV je e, dem Mittel aus den Läufen mit "
        "Born-Term. Nettoladung am Start: am ersten gespeicherten Zeitpunkt; bei N = 0 ist sie nicht null, weil das Salz zufällig auf beide Räume verteilt ist. Welligkeit: größte Standardabweichung der lokalen Membranhöhe."),
    3: ("Gebunden: Schwerpunkt des Peptids höchstens 2 r_c über der Phosphat-Ebene, Mittel über die zweite Hälfte des Laufs. In der Kopfgruppenschicht: Schwerpunkt auf oder unter der "
        "Phosphat-Ebene. Seitenkette bis zur Mitte: ein Bead des Peptids näher als 1 r_c an der Membranmitte. Höhen relativ zur lokalen Membranmitte."),
    4: ("Form aus Periodizität, Löchern und eingeschlossenem Wasser wie auf der Seite zu Kap. 6.1.3; in jedem Lauf hängen alle Moleküle in einem Aggregat zusammen. Fläche je Molekül "
        "und Schicht aus der Kastenbreite am Ende. Dicke der Kettenschicht: Halbwertsbreite des Dichteprofils der Ketten-Beads. Zum Vergleich: reines DMPC hat in diesem Satz 62,9 Å² "
        "je Lipid."),
    5: ("Kontaktwinkel: Kugelkappe durch die Kontur halber Öldichte, Mittel über die zweite Hälfte des Laufs. 180° hieße, der Tropfen berührt die Oberfläche nur in einem Punkt, "
        "0° hieße, das Öl breitet sich als Film aus. Nach dem Ablösen ist im Diagramm 180° eingetragen. Fettsäure am Tropfen: Ketten mit mehr als zwei Öl-Beads im Abstand r_c. Der Tropfen mit Fettsäure im Öl ist um deren Volumen größer."),
    6: ("Abstand der Oberflächen: Mittel der 20 kürzesten Abstände zwischen einem Kopf des Vesikels und einem Kopf der Membran, am Start und im Mittel der zweiten Hälfte des Laufs. "
        "Kationen an einem Kopf: im Abstand r_c um ein Phosphat oder Carboxylat. Brückend: ein Kation mit Köpfen beider Membranen im Abstand 1,5 r_c. Ketten-Kontakte zwischen Vesikel "
        "und Membran zeigen einen Stiel, also den Beginn einer Fusion. Achsenverhältnis: kürzeste durch längste Hauptachse der Ketten-Beads des Vesikels, 1 ist eine Kugel. "
        "Füllung außerhalb: Füll-Beads weiter vom Mittelpunkt entfernt als die äußeren Köpfe."),
    7: "Abstoßungen a bei 298 K für ein Bead-Volumen von 68,8 Å³; gleiche Beads stoßen sich mit 23,03 ab. Je höher der Wert gegen Wasser, desto wasserscheuer.",
}
NOTE = {
    8: ("<h3>Was erreicht ist und was offen bleibt</h3>"
        "<p><b>Basis.</b> Der Dispersionsterm ändert auch die Abstoßung zwischen Ketten und Wasser (Ethan gegen Wasser von 39,3 auf 41,9). Die spannungsfreie Fläche von DMPC sinkt "
        "damit von 62,9 auf 60,5 Å² und liegt auf dem Messwert von 60,6 Å². Der Abstand der Kopfgruppen steigt von 35,5 auf 36,6 Å, kein Lipid wechselt die Seite. Butan, Hexan und Benzol in "
        "Wasser rücken näher an die Messung (Benzol 7,60 gegen 7,80 nach Tabelle 6 der Arbeit von Hsieh u. a.).</p>"
        "<p><b>Ether.</b> In der DMPC-Membran sitzt C12E6 jetzt als Amphiphil: Die Kettenschicht ist bei zwei Molekülen je Lipid 2,5 statt 7,2 nm dick, die Ether-Beads liegen im Mittel "
        "1,5 nm von der Mittelebene, zwischen den Kettenbeads (0,7 nm) und den Phosphaten (2,0 nm). Allein in Wasser bildet es Mizellen mit den Ether-Beads außen. Offen: Der Ether bleibt "
        "bei 298 K um 0,6 bis 1,3 in ln γ∞ zu wasserscheu. Die Messung zeigt, dass Ether zu tiefen Temperaturen hin wasserlöslicher werden; das Modell gibt diese Temperaturabhängigkeit "
        "nicht wieder, seine Wasserstoffbrücke hat eine feste Stärke. Etwa ein Zehntel der Ether-Beads sitzt noch in der Kettenmitte, die Ether-Schicht ragt nicht als gequollene "
        "Bürste ins Wasser, und die Membran löst sich bei zwei C12E6 je Lipid nicht auf. Das ließe sich nur schließen, indem man die Stärke der Brücke zum Ether-Sauerstoff an gemessenen "
        "Aktivitätskoeffizienten kleiner Ether eicht. Das wäre eine Anpassung, und ich habe sie nicht gemacht.</p>"
        "<p><b>Säure.</b> Der Versuch in Abschnitt 1 konnte kein Vesikel zeigen: 1500 Moleküle ergeben als Kugelschale einen Radius von knapp 5 nm, und im Kasten von 26 nm reichen sie "
        "nicht für eine durchgehende Schicht. Als periodische Doppelschicht aus 3600 Molekülen zeigt das Modell die bekannte Folge: ungeladen ein Ölfilm, halb geladen eine geschlossene "
        "Doppelschicht über 10 µs (33,0 Å² je Molekül, Kettenschicht 2,9 nm), voll geladen Zerfall in Mizellen. Die Doppelschicht hält auch mit dem alten Satz AA_C04; neu ist, dass "
        "weniger Carboxylgruppen im Inneren liegen (30 statt 54 % ohne Wasser). Dass ein Komplex aus Säure und Seife fehle, wie ich zuerst vermutet hatte, trifft nicht zu: COSMO-SAC "
        "selbst gibt dem Kontakt von Säure und Carboxylat keinen Vorzug vor Wasser (Faktor 1,1 bis 1,2 in der Kontaktstatistik), und der Satz bildet das ab. Offen bleibt, ob 30 % "
        "vergrabene Säuregruppen zu viel sind; dafür habe ich keinen Messwert.</p>"
        "<p><b>PS-Kopf.</b> Die Fläche sinkt mit dem neuen Satz und dem Serin als einem Bead von 80,3 auf 69,6 Å² (Na⁺) und von 75,3 auf 64,9 Å² (Ca²⁺). Salz ändert daran wenig: "
        "67,1 Å² mit 150 mM NaCl, 64,2 Å² mit 50 mM CaCl₂. Mit Calcium liegt PS damit bei DMPE (64,1 Å²), beide 6 % über DMPC (60,5 Å²), während gemessenes PS und PE enger sind als PC. "
        "Der Rest steckt also nicht in der Ladung, sondern darin, dass im Satz jeder Kopf mit Ammonium breiter ist als der mit Cholin. Meine erste Deutung, es fehle ein Netz aus Brücken "
        "zwischen Ammonium und Phosphat, lag an der falschen Stelle: Die Kontaktstatistik von COSMO-SAC gibt Ammonium–Phosphat keinen Vorzug vor Wasser (Faktor 0,9 bis 1,2), "
        "Cholin–Phosphat einen leichten (1,7 bis 1,9). Der Satz bildet das Modell richtig ab; das Modell selbst hydratisiert das Ammonium stärker, als es zum Phosphat zieht. "
        "COSMO-SAC ist an ungeladenen Molekülen geeicht, für Ionen ist es eine Extrapolation. Dazu kommt, dass der Kopf von PE real etwa ein Bead-Volumen kleiner ist als der von PC "
        "(aus dem Gedächtnis), im Modell aber gleich groß. Echtes DMPE ist bei 310 K im Gel, DMPS nahe am Übergang; der Vergleich gilt für die flüssige Phase.</p>"
        "<p><b>Calcium.</b> Die Menge war nicht zu klein: 0,12 mol/l Ca²⁺ im Kasten, davon etwa 37 mmol/l nicht an einem Kopf, weit über der Schwelle im Experiment "
        "(1 bis 2 mmol/l, aus dem Gedächtnis). Es gab aber keinen Vorrat, nur ein Ca²⁺ je zwei Lipide, und die Ionen starteten ungebunden, sodass das Vesikel schon in den ersten "
        "0,3 µs weggedrückt wurde. Beides ist nachgeholt. Mit festgehaltenen Lipiden setzen sich 27 Ca²⁺ oder 46 Na⁺ zwischen die beiden Oberflächen. Nach dem Loslassen sind sie "
        "innerhalb von 0,3 µs fort, und der Abstand wächst: mit Na⁺ auf 6,8 nm, mit Ca²⁺ auf 3,0 nm, mit zusätzlich 50 mM CaCl₂ auf 2,1 nm (Mittel über die zweite Hälfte des Laufs). Calcium schirmt also ab, und zwar "
        "umso besser, je mehr davon da ist, aber es hält nichts zusammen. An den Köpfen sitzen in beiden Fällen knapp 0,4 Ca²⁺ je Lipid. Das Calcium-Bead ist ein Wasser-Bead mit "
        "Ladung +2: Es kann seine Hydrathülle nicht abgeben, und die Ketten im Modell erstarren nicht. Beides gehört im echten System zur Haftung, bei der ein fast wasserfreier "
        "Komplex aus Calcium und PS entsteht (aus dem Gedächtnis). Mit diesen Bausteinen ist die Haftung nicht zu erwarten.</p>"
        "<p class=\"note\">Nicht neu gerechnet sind die Experimente 2, 3 und 5 und die übrigen Läufe der Experimente 1 und 4. Weil AA_C07 auch die Abstoßung zwischen Ketten und Wasser "
        "ändert, gelten deren Zahlen nur für AA_C04. Für das Glycin-Zwitterion gibt es keine Flüssigkeit mit messbarer Permittivität; im Born-Term steht dafür der Wert von Wasser, "
        "begründet damit, dass Glycin die Permittivität von Wasser erhöht (aus dem Gedächtnis).</p>"),
    1: ("<p>Bekannt ist: Im Sauren trennt sich Ölsäure als Öl ab, im Basischen bildet Oleat Mizellen, und dazwischen, nahe dem scheinbaren pK_a, entstehen Vesikel.</p>"
        "<p>Die beiden Enden zeigt das Modell. Ohne Ladung fließt alles zu einem Tropfen zusammen (aus verteilten Molekülen sind es nach 26 µs noch drei). Mit voller Ladung entstehen "
        "aus verteilten Molekülen 60 Mizellen mit im Mittel 25 Molekülen. Dazwischen nimmt die Größe stetig ab.</p>"
        "<p>Das Vesikel fehlt. Das Stück Doppelschicht mit 50 % Ladung schließt sich nicht, sondern zerfällt in zwei kompakte Aggregate mit 874 und 626 Molekülen, in denen 65 % der "
        "Säureköpfe im Inneren liegen. Meine Deutung: Die ungeladene Säuregruppe ist im Satz nicht wasserfreundlich genug, um an der Oberfläche zu bleiben, und die Wasserstoffbrücke "
        "zwischen Säure und Carboxylat, die echte Fettsäure-Doppelschichten zusammenhält, gibt es im Modell nicht. Die beiden Startpunkte führen nach 26 µs noch zu verschiedenen "
        "Größen; im Gleichgewicht sind die Läufe also nicht.</p>"),
    2: ("<p>Bekannt ist: Über einer kritischen Spannung von einigen Zehntel Volt (aus dem Gedächtnis) entsteht eine wassergefüllte Pore, deren Rand von Kopfgruppen ausgekleidet ist. "
        "Ionen fließen hindurch, die Spannung fällt, die Pore schließt sich.</p>"
        "<p>Im Modell bleibt die Membran bis N = 75 dicht: Kein Ion tritt in 10 µs über. Bei N = 200 öffnet sich zweimal kurz eine Pore (28 und 44 Ionen), bei N = 400 und 600 sofort "
        "eine große (294 und 504 Ionen in weniger als 0,7 µs). Danach ist die Membran wieder geschlossen und hält eine Restladung von 80 bis 167 e. Der Rand der Pore besteht aus "
        "Kopfgruppen, wie im Ausschnitt zu sehen ist.</p>"
        "<p>Ohne Born-Term (gestrichelt) sickern Ionen ständig durch, auch ohne Ungleichgewicht. Erst die Energie, die ein Ion beim Übergang vom Wasser in die Ketten verliert, macht "
        "die Modell-Membran dicht.</p>"
        "<p>Die Spannungen sind Modellwerte. Die Ewald-Summe rechnet überall mit der Permittivität von Wasser. Die Membran ist deshalb ein Kondensator von 15 µF/cm², eine echte hat "
        "etwa 0,5 bis 1 µF/cm² (aus dem Gedächtnis). Bei gleicher Spannung trägt die Modell-Membran also 15- bis 30-mal mehr Ladung, und die Schwelle in Volt ist mit einer Messung "
        "nicht direkt vergleichbar.</p>"),
    3: ("<p>Bekannt ist: Pexiganan, ein Abkömmling des Magainins aus der Froschhaut, bindet bevorzugt an die negativ geladenen Membranen von Bakterien, legt sich als Helix flach in "
        "die Kopfgruppenschicht und bildet bei genügend hoher Dichte Poren, deren Rand aus Peptiden und Lipidköpfen besteht.</p>"
        "<p>Die Auswahl zeigt das Modell deutlich. Auf DMPC/DMPG ist die Hälfte der Peptide nach 0,4 bis 0,7 µs gebunden, am Ende sind es 28 und 32 von 32. Auf reinem DMPC sind es "
        "nach 20 µs erst 14 und 15. Die gebundenen Peptide liegen flach und tief in der Schicht: Bei rund 20 liegt der Schwerpunkt unter der Phosphat-Ebene, und eine hydrophobe "
        "Seitenkette reicht bis nahe an die Membranmitte.</p>"
        "<p>Eine Pore entsteht nicht. Es gibt kein Loch und kein Wasser in der Membranmitte, und kein Peptid durchquert die Membran. Die Peptide an der Unterseite sind alle über den "
        "periodischen Rand der Box dorthin gelangt. Ob 20 µs oder die Dichte von einem Peptid auf 63 Lipide dafür zu wenig sind, zeigen diese Läufe nicht.</p>"),
    4: ("<p>Bekannt ist: Ein Detergens lagert sich in die Membran ein, bis sie gesättigt ist. Darüber zerfällt sie, und am Ende liegen nur noch gemischte Mizellen vor.</p>"
        "<p>Mit Lyso-PC bleibt die Schicht bis R = 1 geschlossen. Bei R = 2 erscheinen nach 10 µs die ersten Löcher (3 bis 4 % der Fläche), bei R = 4 nach 2 µs, und die Schicht wird zu "
        "einem Netz mit 26 % Lochanteil. Oleat wirkt stärker: geschlossen bei R = 1, ein Netz schon bei R = 2. Der Anfang der Auflösung ist also da, mit einer Schwelle, die vom "
        "Detergens abhängt. Freie gemischte Mizellen lösen sich in 10 µs nicht ab; in der periodischen Box bleibt das Netz mit sich selbst verbunden.</p>"
        "<p>Aus dem Wasser heraus geschieht in 20 µs wenig. Die 3200 Lyso-PC bilden sofort Mizellen mit 50 bis 170 Molekülen, nur rund 200 gehen in die Membran, und sie bleibt "
        "geschlossen.</p>"
        "<p>C12E6 ist im Modell kein Detergens. Bei R = 1 liegen die Ether-Beads des Kopfes zwischen Ketten und Phosphaten. Bei R = 2 wandern sie ins Innere, und die Schicht wird zu einer "
        "7 nm dicken Öllage, die das DMPC wie eine Monoschicht bedeckt; die Fläche je Molekül fällt auf 24 bis 27 Å². Das gilt für beide Ether-Bausteine. Der Grund ist der zu wasserscheue "
        "Ether im Partikelsatz (siehe unten). Allein in Wasser bildet das Molekül vier kompakte Aggregate mit den Ether-Beads an der Oberfläche.</p>"),
    6: ("<p>Bekannt ist: Calcium lässt Vesikel aus Phosphatidylserin aneinander haften und verschmelzen, Natrium nicht (aus dem Gedächtnis).</p>"
        "<p>Die Haftung zeigt das Modell nicht. In allen vier Läufen rücken die Oberflächen auseinander, von 0,6 nm auf 1,5 bis 5 nm. Kein Kation sitzt dauerhaft zwischen beiden "
        "Membranen, und die Ketten berühren sich nie. Dabei sitzen 86 % der Calcium-Ionen an einem Lipidkopf, aber immer nur an einer der beiden Oberflächen.</p>"
        "<p>Einen Unterschied zwischen den Ionen gibt es trotzdem. Mit Calcium bleibt das Vesikel im zweiten Durchgang geschlossen. Es wird länglich und verliert in 7 µs 17 % "
        "seiner Füllung. Mit Natrium reißt es in den ersten 2 µs auf und zerfällt in flache Stücke; 73 % der Füllung sind am Ende draußen. Im ersten Durchgang ist die Reihenfolge "
        "dieselbe: 35 % Verlust mit Calcium, 65 % mit Natrium.</p>"
        "<p>Stabil ist ein DMPS-Vesikel dieser Größe im Modell also mit keinem der beiden Ionen, und die Fläche je Lipid liegt über der von DMPC. Gemessen ist Phosphatidylserin "
        "enger gepackt als Phosphatidylcholin (aus dem Gedächtnis). Meine Deutung: Die Köpfe tragen im Modell eine Nettoladung und stoßen sich über die Ewald-Summe mit der "
        "Permittivität von Wasser ab. Die Wasserstoffbrücken zwischen den Köpfen und die Bindung des Calciums unter Verlust seiner Wasserhülle, die im Experiment für Enge und "
        "Haftung sorgen, enthält das Modell nicht. Das Ca²⁺-Bead ist ein Wasser-Bead mit der Ladung +2.</p>"),
    5: ("<p>Bekannt ist: Im Basischen ist die Fettsäure geladen, setzt sich an die Grenze zwischen Öl und Wasser und drängt das Öl von der Oberfläche, bis es sich als Tropfen ablöst. "
        "Im Sauren ist sie ungeladen, löst sich im Öl und wäscht nicht.</p>"
        "<p>Mit der Fettsäure im Öl zeigt das Modell genau das. Als Oleat wandert sie an die Oberfläche des Tropfens, der Tropfen schnürt sich am Fuß ein und hebt nach 0,3 µs von der "
        "polaren Oberfläche ab. Auf der Ester-Oberfläche steigt der Kontaktwinkel von 92° auf 111°, ohne dass sich der Tropfen löst. Als Ölsäure bleibt sie zu 98 % im Öl, und der "
        "Tropfen bleibt liegen (103° gegen 99° ohne Fettsäure).</p>"
        "<p>Aus dem Wasser heraus wirkt die Seife im Modell in 10 µs nicht. Das Oleat bildet sofort Mizellen, und nur 14 bis 19 % erreichen den Tropfen. Der Kontaktwinkel ändert sich "
        "auf keiner der drei Oberflächen um mehr als 5°. Auf der unpolaren Oberfläche breitet sich das Öl aus (58°), auf der polaren zieht es sich zusammen (99°).</p>"),
    7: ("<p class=\"note\" style=\"margin-top:16px\">Gegen die Messung bleibt der Ether zu wasserscheu. Für 1,2-Dimethoxyethan in Wasser liefert das Modell einen Aktivitätskoeffizienten "
        "bei unendlicher Verdünnung von 35 (gauche) oder 148 (gestreckt). Gemessen sind etwa 4 bei 298 K und 7,3 bei 318 K. Der Wert 4 ist aus der Henry-Konstante von Ondo und Dohnal "
        "(2007, gelesen bei henrys-law.org) umgerechnet, mit einem Dampfdruck von etwa 10 kPa aus dem Gedächtnis; 7,3 steht bei chemeo.com. Ethanol trifft dasselbe Modell mit 7,8 gegen "
        "gemessene 3,8 (aus dem Gedächtnis) deutlich besser. Die Wasserstoffbrücke vom Wasser zum Ether-Sauerstoff kommt in COSMO-SAC 2010 zu schwach heraus. Ich habe nichts angepasst; "
        "der C12E6-Kopf im Modell ist also weniger wasserlöslich als der echte. Die Permittivität für den Born-Term der Ethylenoxid-Einheit ist die von Triglyme (7,62), weil ich für "
        "Diglyme keine Quelle gefunden habe.</p>"),
}
STAGE = {
    1: "Ganze Box (26 nm), um das größte Aggregat zentriert, Wasser ausgeblendet.",
    2: "Wasser ausgeblendet; die Wände liegen oben und unten. Der Schnitt geht durch die Stelle des größten Ionenschubs.",
    3: "Ganze Box (25 nm), Wasser und Salz ausgeblendet. „Schnitt“ zeigt eine Scheibe von 3 nm.",
    4: "Ganze Box, Wasser und Salz ausgeblendet.",
    5: "Unterer Teil der Box (24 von 31 nm), um den Tropfen zentriert, Wasser ausgeblendet. Das graue Raster markiert die feste Oberfläche.",
    6: "Scheibe von 9,5 nm durch die Mitte des Vesikels, Wasser ausgeblendet. Die Box ist periodisch: Die Membran erscheint oben und unten.",
    8: "Wasser ausgeblendet. Membranen und Aggregate in der ganzen Box, die Vesikel-Läufe als Scheibe von 9,5 nm durch die Mitte des Vesikels.",
}

X7_ROWS = [
    ["Dimethylether (DME, Satz AA_C05)", "ganzes Molekül", "31,41", "23,82", "25,08"],
    ["Ethylenoxid, gestreckt", "Diglyme − 1,2-Dimethoxyethan", "31,85", "24,41", "25,33"],
    ["Ethylenoxid, gauche (EO, Satz AA_C06)", "Diglyme − 1,2-Dimethoxyethan, beide gauche", "28,25", "24,57", "24,25"],
    ["zum Vergleich: Ethanol", "AA_C04", "27,73", "26,13", "23,21"],
    ["zum Vergleich: Methylacetat", "AA_C04", "30,38", "25,01", "25,04"],
    ["zum Vergleich: Ethan", "AA_C04", "39,29", "23,03", "–"],
]
P[8] = P8
