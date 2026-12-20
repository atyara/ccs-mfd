#!/bin/bash
# Thesis 7.1 (calmodulin), 7.3.3 (insulin on Zn(Ri)2), 7.2 (haemoglobin); GPU build of mfd
cd /c/Projects/ccs-dpd
B=runs/bin/mfd_prot.exe
cam() { # name kbb range seed
  $B protein --model models/cam.txt --mode water --kbb $2 --bb-range "$3" --steps 20000 --frames 400 --water-stride 1000 --seed $4 --out runs/prot/cam_$1 > runs/prot/log_cam_$1.txt 2>&1
}
mkdir -p runs/prot
for k in 0 0.01 0.1 1 2 3 4 5 10; do cam k$k $k all 1; done
for d in 10 20 31 43 56 72 93; do cam s$d 2 1-$d 1; done
for d in 93 72 56 43 31 20 10; do cam l$d 2 $d-143 1; done
for c in 5:108 10:93 15:82 20:72 25:64 31:56 36:49; do s=${c%%:*}; l=${c##*:}; cam c${s}_$l 2 "1-$s,$l-143" 1; done
echo cam_done > runs/prot/cam_done.txt
ins() { # name extra...
  n=$1; shift
  $B protein --mode zn --wall-z --kbb 2 --steps 50000 --frames 200 "$@" --out runs/prot/ins_$n > runs/prot/log_ins_$n.txt 2>&1
}
ins wt --model models/ins_wt.txt
ins his6 --model models/ins_his6.txt
ins his8 --model models/ins_his8.txt
ins mix --model models/ins_wt.txt --n 5 --model2 models/ins_his8.txt --n2 5
echo ins_done > runs/prot/ins_done.txt
$B protein --model models/hb.txt --mode water --water 100000 --kbb 2 --steps 1000000 --frames 2000 --water-stride 1000 --out runs/prot/hb > runs/prot/log_hb.txt 2>&1
echo hb_done > runs/prot/hb_done.txt
for s in 2 3; do for k in 0 0.01 0.1 1 2 10; do cam k${k}_s$s $k all $s; done; done
echo all_done > runs/prot/all_done.txt
