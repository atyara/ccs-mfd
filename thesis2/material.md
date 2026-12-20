# Material zur Endfassung vom 18. Dezember 2026

Die [Arbeit](../paper/main.pdf) beschreibt die ursprünglichen Parameter, die Überarbeitung
und den Vergleich mit Experimenten. Die [deutsche Ergebnisseite](../viz_f/index.html)
zeigt die Versuche mit AA_C08. Die [Hinweise zur Reproduktion](../paper/REPRODUCE.md)
unterscheiden die Prüfung der gespeicherten Werte, die Neuauswertung der Trajektorien
und neue Simulationen.

## Langläufe und Wasserbrücken

| Datei | Inhalt |
|---|---|
| [run_audit.json](run_audit.json) | Archivprüfung der ursprünglichen Läufe |
| [recheck_osmotic.json](recheck_osmotic.json) | Nachprüfung von 29 osmotischen Läufen |
| [repeats.json](repeats.json) | 13 Wiederholungen mit allen Wasserkoordinaten |
| [oleate_long.json](oleate_long.json) | 20 Verläufe bei vier Oleaten pro DMPC, getrennt nach Versuchsgruppe |
| [bridge_trials.csv](bridge_trials.csv) | 252 Neustarts an Wasserbrücken und 42 frühere Kontrollen |
| [bridge_energy.json](bridge_energy.json) | Lokale Energiebeiträge für sieben öffnende und neun wieder schließende Verläufe |
| [oleate_composition.csv](oleate_composition.csv) | Einzelwerte der 32 gleich langen Beobachtungsfenster |
| [oleate_composition.json](oleate_composition.json) | Zeitreihen, Unsicherheitsintervalle und frühe Wasserpfade |

Die Rohdaten im lokalen Arbeitsverzeichnis sind erheblich größer als das Abschlusspaket.
Die lokalen Koordinaten der 80 für die Energieanalyse verwendeten Bilder liegen darin
als [bridge_energy_crops.npz](bridge_energy_crops.npz) vor.

## Ursprüngliche Versuche mit AA_C08

Die folgenden Abbildungsnamen beziehen sich auf das Arbeitsverzeichnis. Die gesetzten
englischen Abbildungen stehen unter [paper/fig](../paper/fig/).

| Datei | Inhalt |
|---|---|
| `results.json` | alle Zahlen der Tabellen (UTF-8), je Abschnitt ein Schlüssel |
| `messwerte.md` | Messwerte aus der Literatur mit Quelle und Fundstelle; [S] = am Original prüfen |
| `fig/*.pdf`, `fig/*.png` | Diagramme (`python tools/f_figs.py`) |
| `fig/bild_*.png` | Bildtafeln, 300 dpi, gleicher Maßstab je Tafel (`python tools/f_bilder.py [name]`) |

## Diagramme
| Datei | zeigt |
|---|---|
| `anker` | ln γ∞ Modell gegen Messung, verankerte Stoffe und Prüfmoleküle |
| `dmpc_profil` | Dichteprofil der DMPC-Membran |
| `fettsaeure` | a Kantenlänge der Schicht gegen die Zeit, b Aggregatgröße gegen den Ladungsanteil |
| `elektroporation` | Ladungsüberschuss gegen die Zeit, mit und ohne Born-Term |
| `peptid` | gebundene Peptide gegen die Zeit, zwei Membranen, je zwei Läufe |
| `detergens` | a Lochanteil, b Fläche je Molekül gegen R |
| `detergens_rand` | Gegenprobe: Flächigkeit des Stücks mit freiem Rand gegen R, drei Detergenzien |
| `tropfen` | a Kontaktwinkel gegen die Zeit (polare Oberfläche), b Winkel für drei Oberflächen |
| `calcium` | Abstand Vesikel–Membran gegen die Zeit |
| `calcium_bindung` | nicht ausgeglichene Ladung je Lipid gegen den Abstand von der Phosphat-Ebene, Na⁺ und Ca²⁺, Modell gegen Gouy–Chapman ohne und mit gemessener Bindungskonstante |

## Bildtafeln
| Datei | zeigt |
|---|---|
| `bild_dmpc`, `bild_membranen` | Schnitt durch DMPC; DMPC, DMPC/DMPG, DMPE |
| `bild_fettsaeure_schicht`, `bild_fettsaeure_verteilt` | Endzustände bei 0 bis 100 % Ladung, beide Startpunkte |
| `bild_pore_imb_200/400/600` | Membran über 10 µs; `_nah`: Ausschnitt um die Pore in Schritten von 0,07 µs, Schnitt und Aufsicht |
| `bild_peptid_pcpg_s1`, `bild_peptid_pc_s1` | Schnitt und Aufsicht nach 20 µs |
| `bild_detergens_oben`, `bild_detergens_schnitt` | drei Detergenzien bei R = 1, 2, 4 |
| `bild_rand_ende`, `bild_rand_zeit_lmpc_r4/c12eo6_r4/oln_r4` | Gegenprobe mit freiem Rand: 13 Endzustände, Blick entlang der dünnsten Richtung; Zeitreihen bei R = 4 |
| `bild_verteilt_ende` | Gegenprobe aus verteiltem Start: vier Endzustände |
| `bild_tropfen_EtOH/MeAc/Et` | Endzustände je Oberfläche; `_OLNin`, `_OLAin`: Zeitreihen mit Fettsäure im Öl |
| `bild_calcium`, `bild_calcium_zeit_*` | Endzustände der drei Fälle; Zeitreihen |

## Mathematik und Herleitungen im Code
| Thema | Stelle |
|---|---|
| COSMO-SAC → χ → a_ij, Dispersionsterm, Donor-Regel, Verankerung | `tools/cosmo_aij.py` (`anchors` druckt die Tabelle) |
| Born-Energie, Ionenpaare, lokale Permittivität | `src/born.rs` |
| Ewald-Summe, Bindungen, Barostat | `src/` der Engine; Seite „MFD-Methode physikalisch nachgeschärft“ |
| Auswertegrößen (Kontaktwinkel, Lochanteil, Aggregate, Brücken) | `tools/x_analysis.py` |
| Gegenprobe Detergens: Aggregate, Hauptachsen, Flächigkeit (nur auf `runs/f7/*` anwenden) | `tools/g_analysis.py`; Läufe `runs/run_g.sh`, `runs/run_g2.sh` |
| Ionenbindung an DMPS: Restladung gegen den Abstand, Stern-Isotherme, Kontakt-Theorem, scheinbare Konstante | `tools/ca_binding.py` (schreibt `<Lauf>/binding.json`) |
