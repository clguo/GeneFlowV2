#!/bin/bash
# Submit exactly with: bsub < 01_generate_images_a100_bsub.sh
#BSUB -q gpua100
#BSUB -J p1_gf_v2hp_gen_s1000
#BSUB -n 8
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -B
#BSUB -N
#BSUB -o /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/generate_%J.out
#BSUB -e /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/logs/generate_%J.err

bash /work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/p1/run_generate.sh
