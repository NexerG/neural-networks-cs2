#!/bin/bash
#SBATCH -p gpu
#SBATCH -n1
#SBATCH --gres gpu
#SBATCH --time=02:30:00
#SBATCH -o runs/slurm-%j.out

# Trains one supervised MIL config on one VU MIF HPC GPU. Usage: sbatch train/slurm_train_mil.sh <config>
singularity exec --nv python313 .venv/bin/python -m train.train_mil --config "$1"
