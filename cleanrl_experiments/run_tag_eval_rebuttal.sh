#!/bin/sh
# Table 15 settings for the Tag runs of the rebuttal (run inside the container, see run_tag_setbased.sh): ORBiT / OCT (paper) and GNN / Deep Sets (ORCA and absolute),
# seeds 0-4; one process per run group and setting group, each with its own CSV (merged afterwards).
cd /workspace/OCRL_Transformer_tag
export PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
mkdir -p results/rebuttal
for exp in Tag_box_agent_3M Tag_box_abs_3M Tag_box_gnn_agent_3M Tag_box_gnn_abs_3M Tag_box_ds_agent_3M Tag_box_ds_abs_3M; do
  python -m cleanrl_experiments.eval.eval_box_csv -p OCRL_Transformer -f config.exp_name=$exp -d 0 1 5 10 \
    -o results/rebuttal/${exp}_distractors.csv --base_dir results/rebuttal/${exp}_d > results/rebuttal/${exp}_distractors.log 2>&1 &
  python -m cleanrl_experiments.eval.eval_box_csv -p OCRL_Transformer -f config.exp_name=$exp -l 0 4 \
    -o results/rebuttal/${exp}_landmarks.csv --base_dir results/rebuttal/${exp}_l > results/rebuttal/${exp}_landmarks.log 2>&1 &
done
wait
echo done > results/rebuttal/ALL_DONE
# merge and table:
#   head -1 results/rebuttal/Tag_box_agent_3M_distractors.csv > results/rebuttal/results_box_rebuttal.csv
#   for f in results/rebuttal/Tag_box_*.csv; do tail -n +2 "$f" >> results/rebuttal/results_box_rebuttal.csv; done
#   python -m cleanrl_experiments.eval.table_tag results/rebuttal/results_box_rebuttal.csv --set-based
