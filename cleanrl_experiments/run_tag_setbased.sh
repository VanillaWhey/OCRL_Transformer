#!/bin/sh
# Rebuttal: GNN and Deep Sets on Tag (box), absolute and ORCA (anchor: agent), seeds 0-4, 3M steps.
# Same PPO settings as the paper's Tag runs (Tag_box_abs_3M / Tag_box_agent_3M); set-layer settings as on Atari
# (GNN d128 b3, Deep Sets d128 b0 p1 with a 128-128 encoder). Runs alternate between the GPUs in $GPUS.
#   GPUS="6 7" sh cleanrl_experiments/run_tag_setbased.sh
GPUS=${GPUS:-"6 7"}
# W&B's system monitor (nvidia_gpu_stats) used 7-8 cores and 261 threads per run on the DGX (20 runs: load > 700);
# disable it (WANDB__DISABLE_STATS: wandb <= 0.18, WANDB_X_DISABLE_STATS: newer versions)
export WANDB__DISABLE_STATS=true WANDB_X_DISABLE_STATS=true
LOG_DIR=${LOG_DIR:-./logs_tag_setbased}
mkdir -p "$LOG_DIR"

set -- $GPUS
n_gpus=$#
i=0
for seed in 0 1 2 3 4; do
  for anchor in abs agent; do
    if [ "$anchor" = agent ]; then orca="--player-name agent"; else orca=""; fi
    for model in gnn ds; do
      if [ "$model" = gnn ]; then
        model_args="--model gnn --num-blocks 3 --emb-dim 128"
      else
        model_args="--model deepsets --num-blocks 0 --emb-dim 128 --encoder-dims 128 128 --num-post-layers 1"
      fi
      gpu=$(echo $GPUS | cut -d" " -f$((i % n_gpus + 1)))
      name="Tag_box_${model}_${anchor}_3M"
      CUDA_VISIBLE_DEVICES=$gpu nohup python -m cleanrl_experiments.cleanrl.ppo_atari_orbit \
        --seed $seed --track --env-id tag/box-v0 --exp-name $name $orca $model_args \
        --total-timesteps 3000000 --wandb-project-name OCRL_Transformer --author CD \
        > "$LOG_DIR/${name}_s${seed}.log" 2>&1 &
      i=$((i + 1))
    done
  done
done
echo "started $i runs on GPUs $GPUS, logs in $LOG_DIR"
wait
echo "all runs finished"
