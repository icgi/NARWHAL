test_features="${1:-/REG2025/examples/features}"
experiment_name="test"
experiment_path="/REG2025/model"
model_file="${experiment_path}/network_epoch_200.pth"
train_json_path="${experiment_path}/train.json"
output_path="${experiment_path}/${experiment_name}"

# Copy index files
mkdir -p "${output_path}"
cp ${experiment_path}/*.json "${output_path}"

python3 -m src.evaluation.evaluate_external_data \
    --config-path "${experiment_path}" \
    model.model_checkpoint=${model_file} \
    eval.test_data_path=${test_features} \
    data.experiment_name=${experiment_name} \
    data.experiment_path=${experiment_path} \
    data.train_json_path=${train_json_path} \
    training.train_data_part=1 \
    training.batch_size=1 \
    training.bag_size=null \
    other.disable_TQDM=false \
    eval.run_embedding=false 

echo -e "\nRunning prediction post-processing"
python3 scripts/fix_newline_space_issues.py

result_file="${output_path}/decoder_predictions_external_fixed.json"
echo -e "\nFinal predictions"
cat $result_file 
echo -e "\nInference completed."

# Copy result to output path
if [ -n "$2" ]; then
    mkdir -p "$2"
    cp "$result_file" "$2"
fi
