export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0,1,2,3

models=(
    Qwen3-VL-4B-Thinking
)

for model in "${models[@]}"; do
    # 1. generate representations
    # echo generate reps on $model ...
    # python generate_activation.py --model $model --layers 31 --dataset math_train_12k --sample_num 100
    # python generate_gt_activation.py --model $model --layers 31 --dataset math_train_12k --sample_num 100

    # 2. compute mutual information
    echo compute mi on $model ...
    python cal_mi.py  &

done

