ground_truth_json="PATH_TO_GT_JSON"
predictions_json="PATH_TO_DECODER_PREDICTIONS_FIXED.JSON"

python3 -m src.evaluation.evaluators.REG_evaluator \
    --ground_truth_json "${ground_truth_json}" \
    --predictions_json "${predictions_json}"
