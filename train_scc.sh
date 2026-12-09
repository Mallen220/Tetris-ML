#!/bin/bash -l
# Submit from the repo folder with:  qsub train_scc.sh
#$ -P cs350rm
#$ -N tetris_dqn
#$ -l h_rt=24:00:00
#$ -pe omp 4
#$ -j y
#$ -cwd
set -e  # stop at the first failed setup step instead of running with the wrong Python

module load python3/3.13.8
# First run builds the venv; later runs reuse it instead of re-downloading torch.
if [ ! -d .venv ]; then
    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; exit 1; }
fi
source .venv/bin/activate

export SDL_VIDEODRIVER=dummy  # pygame opens a window; there is no display on compute nodes
# Stop training at 23.5h, leaving 30 min to save the model, replay buffer, CSV and timelapse.
export TRAIN_HOURS=23.5

python MLPlayable.py
