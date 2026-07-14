#! /bin/bash
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2        # match mcmc.num_threads=32 in the config
#SBATCH --mem-per-cpu=4000mb      # 32 * 4000mb = 128GB total
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=baburish@msu.edu
#SBATCH --job-name=gamera
#SBATCH -o /mnt/scratch/baburish/hawc/Gamera-Time-Dependent-Framework/logs/slurm-%j.log
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source /mnt/home/baburish/miniconda3/miniconda/etc/profile.d/conda.sh
conda activate new_hal

cd /mnt/scratch/baburish/hawc/Gamera-Time-Dependent-Framework

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Start: $(date)"

python main.py --config configs/j1813_pwn_leptonic.yaml --gamera-lib /mnt/scratch/baburish/hawc/GAMERA/lib/ | tee /mnt/scratch/baburish/hawc/Gamera-Time-Dependent-Framework/logs/pylog.log