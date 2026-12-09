#!/bin/bash -l
# Submit from the repo folder with:  qsub train_scc.sh
#$ -P TetrisTime
#$ -N tetris_dqn
#$ -l h_rt=24:00:00
#$ -pe omp 4
#$ -j y
#$ -cwd

module load python3
source .venv/bin/activate

export SDL_VIDEODRIVER=dummy  # pygame opens a window; there is no display on compute nodes
# Stop training at 23.5h, leaving 30 min to save the model, replay buffer, CSV and timelapse.
export TRAIN_HOURS=23.5

python MLPlayable.py
