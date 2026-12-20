#!/bin/bash
# Thesis 7.3.1 / 7.3.2: Zn(Ri)2 layers with amino acids and His_n peptides (ZnAc a_ij estimated
# from thesis fig. 3.14). 310 K, 300 minimisation steps.
cd /c/Projects/ccs-dpd
BIN=runs/bin/mfd_zn.exe
$BIN zn --mode single --steps 20000 --minimize 300 --frames 200 --water-stride 20 --out runs/zn_single > runs/log_zn_single.txt 2>&1
for p in Phe Ala Leu Ile Pro Trp; do
  $BIN zn --mode mix --partner $p --wall-z --steps 40000 --freeze-steps 5000 --minimize 300 --frames 200 --water-stride 20 --out runs/zn_mix_$p > runs/log_zn_mix_$p.txt 2>&1
done
for n in 6 8 10; do
  $BIN zn --mode hisn --his $n --wall-z --steps 50000 --minimize 300 --frames 250 --water-stride 20 --out runs/zn_his$n > runs/log_zn_his$n.txt 2>&1
done
python tools/zn_analysis.py runs/zn_single runs/zn_mix_* runs/zn_his6 runs/zn_his8 runs/zn_his10 > runs/log_zn_analysis.txt 2>&1
echo done > runs/zn_done.txt
