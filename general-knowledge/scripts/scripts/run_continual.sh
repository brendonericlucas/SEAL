#!/bin/bash
#SBATCH --job-name=continual
#SBATCH --partition=uri-gpu
#SBATCH --gres=gpu:2 
#SBATCH --time=02:00:00 
#SBATCH --output=/work/pi\_csc592\_uri\_edu/brendon\_lucas\_uri\_edu/SEAL/logs/%A\_%x.log
#SBATCH --nodes=1
#SBATCH --mem=64G


# -------- Environment ------------------------------------------------ #
source /work/pi_csc592_uri_edu/brendon_lucas_uri_edu/SEAL/seal_env/bin/activate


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
INDEX=${1:-0}                    # 0 = Baseline, 1 = Orthogonal Merge
ORTHOGONAL_MERGE=${2:-false}     # Set to true (with INDEX=1) for Orthogonal Merge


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
# PORT=$((8001 + INDEX)) very bad idea to do this on a HPC cluster that requires resource sharing
# ZMQ_PORT=$((5555 + INDEX)) very bad idea to do this on a HPC cluster that requires resource sharing
read PORT ZMQ_PORT < <(python3 -c "
import socket
s1 = socket.socket(); s1.bind(('127.0.0.1', 0))
s2 = socket.socket(); s2.bind(('0.0.0.0', 0))
print(s1.getsockname()[1], s2.getsockname()[1])
s1.close(); s2.close()
")
echo "Assigned dynamic ports: VLLM_PORT=${PORT}, ZMQ_PORT=${ZMQ_PORT}"


SEED=42                    # Locked across both runs for identical passages


MAX_TOKENS=8192
TEMPERATURE=1.0
TOP_P=0.95


N_SEQUENCES=2              # Set to 1 or 2 for a faster run tonight
N_DATAPOINTS=8
# --------------------------------------------------------------------- #


export CUDA_VISIBLE_DEVICES=${PY_DRIVER_GPU},${VLLM_SERVER_GPUS}
export HF_HUB_OFFLINE=1

EXTRA_ARGS=()
if [ "${ORTHOGONAL_MERGE}" = true ]; then
    EXTRA_ARGS+=(--orthogonal_merge)
fi


# -------- Launch Driver ---------------------------------------------- #
echo "Starting continual self-edits driver (INDEX=${INDEX}, ORTHOGONAL_MERGE=${ORTHOGONAL_MERGE}) on GPU ${PY_DRIVER_GPU}"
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

