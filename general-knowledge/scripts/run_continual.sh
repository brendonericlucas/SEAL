#!/bin/bash
#SBATCH --job-name=continual
#SBATCH --output=/work/pi\_csc592\_uri\_edu/brendon\_lucas\_uri\_edu/SEAL/logs/%A\_%x.log
#SBATCH --partition=uri-gpu,gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=06:00:00


# -------- Environment ------------------------------------------------ #
source /work/pi_csc592_uri_edu/brendon_lucas_uri_edu/SEAL/seal_env/bin


WORK_DIR="/work/pi_csc592_uri_edu/brendon_lucas_uri_edu"
SEAL_DIR="${WORK_DIR}/SEAL"
cd "${SEAL_DIR}"


# Lock down .env permissions and load API key
chmod 600 "${SEAL_DIR}/.env"
set -a
source "${SEAL_DIR}/.env"
set +a


# Keep Hugging Face cache and results under /work
export HF_HOME="${WORK_DIR}/hf_cache"
mkdir -p "${HF_HOME}"


# -------- User-editable ---------------------------------------------- #
INDEX=0                    # 0 = Baseline, 1 = Orthogonal Merge
ORTHOGONAL_MERGE=false     # Set to true (with INDEX=1) for Orthogonal Merge


MODEL_NAME="Qwen/Qwen2.5-7B"
DATASET="general-knowledge/data/squad_val.json"
OUTPUT_DIR="${WORK_DIR}/seal_results/run${INDEX}"
mkdir -p "${OUTPUT_DIR}"


# LoRA / tuning hyperparameters
LORA_RANK=32
LORA_ALPHA=64
LORA_DROPOUT=0
FINETUNE_EPOCHS=10
FINETUNE_LR=1e-3
BATCH_SIZE=1
GRAD_ACC=1


# Infrastructure layout
VLLM_SERVER_GPUS="0"
PY_DRIVER_GPU="1"
PORT=$((8001 + INDEX))
ZMQ_PORT=$((5555 + INDEX))
SEED=42                    # Locked across both runs for identical passages


MAX_TOKENS=8192
TEMPERATURE=1.0
TOP_P=0.95


N_SEQUENCES=8              # Set to 1 or 2 for a faster run tonight
N_DATAPOINTS=8
# --------------------------------------------------------------------- #


export CUDA_VISIBLE_DEVICES=${PY_DRIVER_GPU},${VLLM_SERVER_GPUS}


EXTRA_ARGS=()
if [ "${ORTHOGONAL_MERGE}" = true ]; then
    EXTRA_ARGS+=(--orthogonal_merge)
fi


# -------- Launch Driver ---------------------------------------------- #
echo "Starting continual self-edits driver (INDEX=${INDEX}, ORTHOGONAL_MERGE=${ORTHOGONAL_MERGE}) on GPU ${PY_DRIVER_GPU}"
export PYTHONUNBUFFERED=1
python3 -u -c "import torch, vllm; print('CUDA ok:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"
timeout 120s vllm serve Qwen/Qwen2.5-7B --host 127.0.0.1 --port 8001 --max-model-len 2048 --enable-lora --max-lora-rank 32 --trust-remote-code 2>&1
echo "vllm exit code: $?"
exit 1

python3 -u -m general-knowledge.src.continual.continual_self_edits \
    --dataset "${DATASET}" \
    --model "${MODEL_NAME}" \
    --lora_rank ${LORA_RANK} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --finetune_epochs ${FINETUNE_EPOCHS} \
    --finetune_lr ${FINETUNE_LR} \
    --batch_size ${BATCH_SIZE} \
    --gradient_accumulation_steps ${GRAD_ACC} \
    --n_sequences ${N_SEQUENCES} \
    --n_datapoints ${N_DATAPOINTS} \
    --output_dir "${OUTPUT_DIR}" \
    --gpus "${VLLM_SERVER_GPUS},${PY_DRIVER_GPU}" \
    --vllm_port ${PORT} \
    --zmq_port ${ZMQ_PORT} \
    --temperature ${TEMPERATURE} \
    --top_p ${TOP_P} \
    --max_tokens ${MAX_TOKENS} \
    --seed ${SEED} \
    "${EXTRA_ARGS[@]}"


echo "Job finished."
