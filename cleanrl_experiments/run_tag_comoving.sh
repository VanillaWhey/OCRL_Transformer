#!/bin/sh
# Tag (box) with ORCA in the agent's comoving frame (--anchor-frame comoving: positions and velocities relative to
# the agent, headings and turn rates untouched = ORCA as on Atari, without rotation). ORBiT and PPObj, seeds 0-4,
# otherwise the paper's commands (Tag_box_agent_3M / Tag_box_agent_3M_obj, same W&B projects). Runs alternate
# between the GPUs in $GPUS. Run from the repository root:
#   GPUS="1 3 4 13" sh cleanrl_experiments/run_tag_comoving.sh
GPUS=${GPUS:-"1 3 4 13"}
export WANDB__DISABLE_STATS=true WANDB_X_DISABLE_STATS=true  # W&B's system monitor: many cores and threads per run
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
LOG_DIR=${LOG_DIR:-./logs_tag_comoving}
mkdir -p "$LOG_DIR"

set -- $GPUS
n_gpus=$#
i=0
for seed in 0 1 2 3 4; do
  for model in orbit obj; do
    if [ "$model" = orbit ]; then
      name="Tag_box_agent_comoving_3M"; project="--wandb-project-name OCRL_Transformer"
    else
      name="Tag_box_agent_comoving_3M_obj"; project=""  # PPObj's default project (PPObj-v2), as in the paper
    fi
    gpu=$(echo $GPUS | cut -d" " -f$((i % n_gpus + 1)))
    CUDA_VISIBLE_DEVICES=$gpu nohup python -m cleanrl_experiments.cleanrl.ppo_atari_$model \
      --seed $seed --track --env-id tag/box-v0 --exp-name $name --player-name agent --anchor-frame comoving \
      --total-timesteps 3000000 $project --author CD \
      > "$LOG_DIR/${name}_s${seed}.log" 2>&1 &
    echo "[$(date '+%F %T')] GPU $gpu start ${name}_s${seed}"
    i=$((i + 1))
  done
done
echo "started $i runs on GPUs $GPUS, logs in $LOG_DIR"
wait
echo "all runs finished"
