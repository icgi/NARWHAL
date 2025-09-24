name="test"
echo "Running training with $name"
python3 -m src.train \
    data.experiment_name=$name \
    training.bag_size=512 \
    training.num_channels=4096 \
    eval.run_embedding=false \
    model.train_device="cuda:0" \
    model.eval_device="cuda:1" #Note: Set eval.run_text and eval.run_embedding to false if you only have 1 GPU