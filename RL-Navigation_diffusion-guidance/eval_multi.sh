for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model linear
done

for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model normal
done

for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model exp
done

for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model sigmoid
done

for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model linear_clip
done
for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model dipo
done
for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model qvpo
done
for seed in {15..19}; do
    python eval_qsm_graph_multi_fast.py --model_seed $seed --diffusion_model qvpo_w/o_q
done