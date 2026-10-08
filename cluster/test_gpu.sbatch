#!/bin/bash -l
# Test rapide (partition gpudev, 15 min) : GPU visible, et quelques pas de chaque script.
#     sbatch --partition=gpudev --time=00:15:00 cluster/test_gpu.sbatch
#SBATCH -J nnft_test
#SBATCH -o /ptmp/%u/nnft/logs/test.%j.out
#SBATCH -e /ptmp/%u/nnft/logs/test.%j.err
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60000
#SBATCH --time=00:15:00

source ~/NNFT_moment_matching/cluster/common.sh
T=$OUT/test_$SLURM_JOB_ID

srun python -u moment_matching_phi4.py --loss sd --model mlp --hidden_dim 64 --depth 2 \
    --w4 1 --w6 1 --sd_drop_r1 --z2 --init_hartree --batch_size 65536 --n_epochs 20 \
    --print_every 10 --n_val_samples 20000 --device cuda --seed 1 --outdir $T/sd

srun python -u train_fisher_phi4.py --critic_init out_fisher_hartree/critic_best.pt \
    --n_steps 20 --n_critic 20 --print_every 10 --save_every 10 --n_val_samples 20000 \
    --audit_steps 10 --device cuda --seed 1 --outdir $T/fns

srun python -u pretrain_siren_hartree.py --proj_grid 52 --batch_size 4096 --n_steps 20 \
    --eval_every 10 --device cuda --seed 1 --outdir $T/pre
srun python -u train_fisher_phi4.py --critic_init out_fisher_hartree/critic_best.pt \
    --generator siren --generator_init $T/pre/siren_pretrained.pt --proj_grid 52 \
    --n_steps 20 --n_critic 5 --print_every 10 --save_every 10 --n_val_samples 20000 \
    --audit_steps 10 --ema_decay 0.9998 --device cuda --seed 1 --outdir $T/siren
# audit_critic.py n'a encore jamais tourne : on le teste sur les deux mini-runs
srun python -u audit_critic.py --source run --run $T/fns --hartree_critic out_fisher_hartree/critic_best.pt \
    --critics training hartree --steps 20 --eval_every 10 --n_val 4096 --n_test 8192 --device cuda
srun python -u audit_critic.py --source run --run $T/siren --critics training --steps 20 \
    --eval_every 10 --n_val 4096 --n_test 8192 --device cuda
echo "TEST OK"
