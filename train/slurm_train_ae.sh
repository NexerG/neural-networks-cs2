#!/bin/bash
#SBATCH -p gpu
#SBATCH -n1
#SBATCH --gres gpu
#SBATCH --time=06:30:00
#SBATCH -o runs/slurm-%j.out

# Trains one autoencoder config on one VU MIF HPC GPU. Usage: sbatch train/slurm_train_ae.sh <config>
singularity exec --nv python313.sif .venv/bin/python -m train.train_ae --config "$1"
