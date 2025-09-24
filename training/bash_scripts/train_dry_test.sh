name="test"
echo "Running training with $name"
#Note: Set eval.run_text and eval.run_embedding to false if you only have 1 GPU
python3 -m src.train \
    data.experiment_name=$name \
    model.num_channels=1024 \
    model.num_layers_transformer=12 \
    eval.run_embedding=false \
    model.train_device="cuda:0" \
    model.eval_device="cuda:1" \
    other.dry_run=true \
    other.verbose=true \
    data.max_num_datapoints=128 \