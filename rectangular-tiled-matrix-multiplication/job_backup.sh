#!/bin/bash
#SBATCH --job-name="ce-lab3-part4_backup"
#SBATCH --partition=visual
#SBATCH --time=0-00:01:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --output=ce-lab3-part4-%j.out
#SBATCH --account=Education-EEMCS-Courses-CESE4130

module load cuda/12.5
make
srun ./matmult-tiled

