#!/usr/bin/env bash
# nohup bash run_ablation_A1_A5_repeat4.sh > ablation_A1_A5_master.log 2>&1 &

set -e
set -o pipefail

export PYTHONUNBUFFERED=1

# ============================================================
# GPU settings
# 3 张 GPU，每张 GPU 同时跑 2 个任务，总并行数 = 6
# ============================================================
GPU_IDS=(1 2)
JOBS_PER_GPU=2

# ============================================================
# Basic settings
# ============================================================
DATA_ROOT=${DATA_ROOT:-"/vol/lh/HSMS/Datasets"}
DATASET=${DATASET:-"Pavia"}
SCALE_RATIO=${SCALE_RATIO:-4}
N_SELECT_BANDS=${N_SELECT_BANDS:-4}

IMAGE_SIZE=${IMAGE_SIZE:-128}
N_FEATS=${N_FEATS:-64}
NUM_BASIS=${NUM_BASIS:-8}
N_EPOCHS=${N_EPOCHS:-1000}
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-64}
LR=${LR:-1e-4}

MODEL_ROOT=${MODEL_ROOT:-"./checkpoints_ablation_06"}
LOG_ROOT=${LOG_ROOT:-"./logs_ablation_06"}

mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}"

# ============================================================
# Task settings
# 每个 seed 跑 4 遍
# ============================================================
SEEDS=(123 456 789)
RUN_IDS=(1 2 3 4)

TASKS=()

for RUN_ID in "${RUN_IDS[@]}"; do
    for SEED in "${SEEDS[@]}"; do

        TASKS+=("A1_global_only global 0 ${SEED} ${RUN_ID}")
        TASKS+=("A2_local_only local 0 ${SEED} ${RUN_ID}")
        TASKS+=("A3_local_global_delta local 1 ${SEED} ${RUN_ID}")
        TASKS+=("A4_full full 1 ${SEED} ${RUN_ID}")
        TASKS+=("A5_full_without_global_delta full 0 ${SEED} ${RUN_ID}")

    done
done

run_one_task () {
    GPU_ID=$1
    EXP_NAME=$2
    MODEL_VARIANT=$3
    USE_GLOBAL_DELTA=$4
    SEED=$5
    RUN_ID=$6

    # SAVE_DIR="${MODEL_ROOT}/${EXP_NAME}/seed_${SEED}/run_${RUN_ID}"
    SAVE_DIR="${MODEL_ROOT}/${DATASET}×${SCALE_RATIO}/${EXP_NAME}/seed_${SEED}/run_${RUN_ID}"
    LOG_FILE="${LOG_ROOT}/${EXP_NAME}_seed_${SEED}_run_${RUN_ID}.log"

    mkdir -p "${SAVE_DIR}"

    {
        echo "============================================================"
        echo "[Start] ${EXP_NAME} | seed=${SEED} | run=${RUN_ID} | GPU=${GPU_ID}"
        echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "Save dir: ${SAVE_DIR}"
        echo "Log file: ${LOG_FILE}"
        echo "============================================================"
    } | tee "${LOG_FILE}"

    CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 python -u main.py \
        -dataset "${DATASET}" \
        --data_root "${DATA_ROOT}" \
        --scale_ratio "${SCALE_RATIO}" \
        --n_select_bands "${N_SELECT_BANDS}" \
        --model_path "${SAVE_DIR}" \
        --model_variant "${MODEL_VARIANT}" \
        --use_global_delta "${USE_GLOBAL_DELTA}" \
        --use_sam_loss 0 \
        --lambda_sam 0.001 \
        --use_msi_loss 0 \
        --lambda_msi 0.05 \
        --n_epochs "${N_EPOCHS}" \
        --lr "${LR}" \
        --image_size "${IMAGE_SIZE}" \
        --n_feats "${N_FEATS}" \
        --num_basis "${NUM_BASIS}" \
        --seed "${SEED}" \
        --log_every 100 \
        --steps_per_epoch "${STEPS_PER_EPOCH}" \
        2>&1 | tee -a "${LOG_FILE}"

    {
        echo "============================================================"
        echo "[Done] ${EXP_NAME} | seed=${SEED} | run=${RUN_ID} | GPU=${GPU_ID}"
        echo "End time: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "============================================================"
    } | tee -a "${LOG_FILE}"
}

# ============================================================
# Build GPU slots
# 例如 GPU_IDS=(0 1), JOBS_PER_GPU=2
# 得到 SLOT_GPUS=(0 0 1 1)
# ============================================================
declare -a SLOT_GPUS
declare -a SLOT_PIDS
declare -a SLOT_BUSY
declare -a SLOT_JOB

SLOT_IDX=0
for GPU_ID in "${GPU_IDS[@]}"; do
    for ((j=0; j<JOBS_PER_GPU; j++)); do
        SLOT_GPUS[$SLOT_IDX]="${GPU_ID}"
        SLOT_PIDS[$SLOT_IDX]=""
        SLOT_BUSY[$SLOT_IDX]=0
        SLOT_JOB[$SLOT_IDX]=""
        SLOT_IDX=$((SLOT_IDX + 1))
    done
done

TOTAL_SLOTS=${#SLOT_GPUS[@]}
TASK_IDX=0
TOTAL_TASKS=${#TASKS[@]}

echo "============================================================"
echo "[A1-A5 Parallel Ablation Start]"
echo "GPUs              : ${GPU_IDS[*]}"
echo "Jobs per GPU      : ${JOBS_PER_GPU}"
echo "Total parallel    : ${TOTAL_SLOTS}"
echo "Total tasks       : ${TOTAL_TASKS}"
echo "Dataset           : ${DATASET}"
echo "Scale ratio       : ${SCALE_RATIO}"
echo "Start time        : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

while [[ ${TASK_IDX} -lt ${TOTAL_TASKS} ]]; do
    launched=0

    for i in "${!SLOT_GPUS[@]}"; do

        # 如果 slot 忙，检查对应任务是否结束
        if [[ "${SLOT_BUSY[$i]}" -eq 1 ]]; then
            if ! kill -0 "${SLOT_PIDS[$i]}" 2>/dev/null; then
                wait "${SLOT_PIDS[$i]}" || {
                    echo "[Error] Job failed on GPU ${SLOT_GPUS[$i]} slot=${i}: ${SLOT_JOB[$i]}"
                    exit 1
                }

                echo "[Free] GPU ${SLOT_GPUS[$i]} slot=${i} finished: ${SLOT_JOB[$i]}"

                SLOT_BUSY[$i]=0
                SLOT_PIDS[$i]=""
                SLOT_JOB[$i]=""
            fi
        fi

        # 如果 slot 空闲，启动新任务
        if [[ "${SLOT_BUSY[$i]}" -eq 0 && ${TASK_IDX} -lt ${TOTAL_TASKS} ]]; then
            TASK="${TASKS[$TASK_IDX]}"
            read -r EXP_NAME MODEL_VARIANT USE_GLOBAL_DELTA SEED RUN_ID <<< "${TASK}"

            GPU_ID="${SLOT_GPUS[$i]}"

            echo "[Launch] task_index=${TASK_IDX} | GPU=${GPU_ID} | slot=${i} | ${EXP_NAME} seed=${SEED} run=${RUN_ID}"

            run_one_task "${GPU_ID}" "${EXP_NAME}" "${MODEL_VARIANT}" "${USE_GLOBAL_DELTA}" "${SEED}" "${RUN_ID}" &

            SLOT_PIDS[$i]=$!
            SLOT_BUSY[$i]=1
            SLOT_JOB[$i]="${EXP_NAME}_seed_${SEED}_run_${RUN_ID}"

            TASK_IDX=$((TASK_IDX + 1))
            launched=1
        fi
    done

    if [[ "${launched}" -eq 0 ]]; then
        sleep 30
    fi
done

# 等待剩余任务结束
for i in "${!SLOT_GPUS[@]}"; do
    if [[ "${SLOT_BUSY[$i]}" -eq 1 ]]; then
        wait "${SLOT_PIDS[$i]}" || {
            echo "[Error] Job failed on GPU ${SLOT_GPUS[$i]} slot=${i}: ${SLOT_JOB[$i]}"
            exit 1
        }

        echo "[Done Remaining] GPU ${SLOT_GPUS[$i]} slot=${i} finished: ${SLOT_JOB[$i]}"
    fi
done

echo "============================================================"
echo "All A1-A5 parallel ablation experiments completed."
echo "Finish time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Logs       : ${LOG_ROOT}"
echo "Checkpoints: ${MODEL_ROOT}"
echo "============================================================"