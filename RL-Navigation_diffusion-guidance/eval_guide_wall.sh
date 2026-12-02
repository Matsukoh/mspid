for seed in {15..19}; do
    for scale in $(seq 50 -1 31); do
        python eval_qscore_matching_graph_guaidance.py --environment_mode wall --human 3 --current_scenario front_corridor --guidance --model_seed $seed --scale $scale --render_num 0  --over_write --qsm_model linear
    done
done