#!/bin/bash
#SBATCH --job-name=hopt-1_extract
#SBATCH --time=24:00:00
#SBATCH --output=logs/%A/array_job_%A_%a.out
#SBATCH --array=1-1000
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1

JOB_DIR=jobs/JOB_$SLURM_ARRAY_JOB_ID
mkdir -p $JOB_DIR

INPUT_FILE="$1"
OUTPUT="$2"
BASENAME=`basename $INPUT_FILE`
BASENAME="${BASENAME%.*}"
TASK_INPUT_FILE=$JOB_DIR/input.${SLURM_ARRAY_TASK_ID}

echo "Input file: $INPUT_FILE"
echo "Task input file: $TASK_INPUT_FILE"

# Create task_input file
sed -n ${SLURM_ARRAY_TASK_ID}~${SLURM_ARRAY_TASK_MAX}p $INPUT_FILE > $TASK_INPUT_FILE

CMD="docker-compose pull hopt1; docker-compose run hopt1 bash ./scripts/extract_features_hopt-1.sh ${TASK_INPUT_FILE} ${OUTPUT}"
echo "CMD: $CMD"
srun bash -c "$CMD"
