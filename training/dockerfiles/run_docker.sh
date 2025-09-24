docker run -v /PATH_TO_REG_CODE/:/REG2025 -it --ipc=host --gpus ${SLURM_STEP_GPUS:-all} reg2025-training:v1

