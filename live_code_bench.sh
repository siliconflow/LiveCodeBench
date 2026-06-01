source env.sh

# export HF_DATASETS_CACHE="/data1/datasets"
# export HF_DATASETS_OFFLINE=1

export CODE_GENERATION_DATASET_PATH="/data1/datasets/livecodebench/code_generation_lite"

export DEEPSEEK_API_URL="https://api-cs.siliconflow.cn"
export DEEPSEEK_API_KEY="sk-xxxx"

MODEL="deepseek-ai/DeepSeek-V4-Pro/preview-test"

python -m lcb_runner.runner.main \
  --model ${MODEL} \
  --scenario codegeneration \
  --release_version v7 \
  --evaluate \
  --n 1 \
  --temperature 1.0 \
  --top_p 1.0 \
  --max_tokens 393216 \
  --multiprocess 4 \
  --num_process_evaluate 2 \
  --openai_timeout 3600 \
  --internal_auth \

  # --debug \