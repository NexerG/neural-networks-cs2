# Run training on the VU MIF HPC (2026-12-06)

- Source: https://mif.vu.lt/itwiki/hpc and https://mif.vu.lt/itwiki/hpc:gpu (Lithuanian).
- Slurm. Partition `gpu`: NVIDIA DGX-1 nodes, 8 × V100 per node; 12,500 MB RAM per reserved CPU core. Default time limit 2 h when `--time` is not given; no maximum listed.
- MIF users: 100 GPU-h and 2,000 CPU-h per month, no registration. Remaining: `sshare -l -A <user>_mif -p -o GrpTRESMins,GrpTRESRaw,TRESRunMins` (minutes).
- Login: `ssh <user>@hpc.mif.vu.lt` with a key uploaded at https://mif.vu.lt/ldap/sshkey.php. Backup host `sk2.mif.vu.lt`. Port 22 answered directly from outside the MIF network (2026-12-06). No Slurm jobs for the first 5 min after the first login.
- Storage: `/scratch/lustre/home/<user>`, same on all nodes; clean up after a run.
- Torch: the local `torch==2.11.0+cu128` is built for sm_75 and up only (no V100, sm_70) → `requirements-hpc.txt` pins `2.11.0+cu126`.
- Python: container `python313.sif` from `docker://python:3.13.3-slim` (same Python as local), venv `.venv` used inside it.

## Steps
1. Local: `git -c core.autocrlf=false archive HEAD` (LF endings; `sbatch` rejects CRLF scripts) and a tar of the needed shard folder, `scp` both to `/scratch/lustre/home/<user>/cs2/`, unpack so paths match the configs.
2. Cluster, once: `singularity build python313.sif docker://python:3.13.3-slim`; `singularity exec python313.sif python -m venv .venv`; `singularity exec python313.sif .venv/bin/pip install -r requirements-hpc.txt`.
3. `mkdir -p runs; sbatch train/slurm_train_ae.sh configs/<...>.yaml`; watch with `squeue -u <user>`. Stop by hand: `scancel <jobid>` — `best.pt` / `last.pt` of the last finished epoch stay; `metrics.jsonl` `stopped` stays null.
4. Copy `runs/<id>` back with `scp -r`, evaluate locally (CS2CD shards are local), delete the cluster copy.
