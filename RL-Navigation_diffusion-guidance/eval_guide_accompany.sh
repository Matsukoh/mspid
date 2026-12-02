start=1.1
end=2.9
step=0.1

# for seed in {15..19}; do
#     for scale in $(seq $start $step $end); do
#         python eval_qscore_matching_graph_guaidance.py \
#             --environment_mode accompany \
#             --human 5 \
#             --current_scenario circle_front \
#             --guidance \
#             --model_seed $seed \
#             --scale $scale \
#             --render_num 1 \
#             --over_write \
#             --qsm_model normal
#     done
# done

for seed in {15..17}; do
    for scale in $(seq $start $step $end); do
        python eval_qscore_matching_graph_guaidance.py \
            --environment_mode accompany \
            --human 5 \
            --current_scenario circle_front \
            --guidance \
            --model_seed $seed \
            --scale $scale \
            --render_num 1 \
            --over_write \
            --qsm_model linear
    done
done