# 设置可见显卡
CUDA_VISIBLE_DEVICES=0,1,2

deepspeed Deepspeed_pretrain.py \
    --config_name /data1/chy/LLM/Model_save/Qwen2.5 \
    --tokenizer_name /data1/chy/LLM/Model_save/Qwen2.5 \
    --train_files /data1/chy/LLM/seq-monkey/mobvoi_seq_monkey_general_open_corpus.jsonl \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --do_train \
    --output_dir /data1/chy/LLM/AutoLLM/pretrained_model \
    --eval_strategy  no \
    --learning_rate 1e-4 \
    --num_train_epochs 1 \
    --warmup_steps 200 \
    --logging_dir /data1/chy/LLM/AutoLLM/log_dir \
    --logging_strategy steps \
    --logging_steps 5 \
    --save_strategy steps \
    --save_steps 100 \
    --preprocessing_num_workers 10 \
    --save_total_limit 1 \
    --seed 12 \
    --block_size 2048 \
    --bf16 \
    --gradient_checkpointing \
    --deepspeed /data1/chy/LLM/AutoLLM/deepspeed_zero_config.json \
    --report_to swanlab
    # --resume_from_checkpoint ${output_model}/checkpoint-20400 \
