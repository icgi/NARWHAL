if [ -z "$HF_TOKEN" ]; then
    echo "❌ Error: HF_TOKEN environment variable is not set, please set it before running EXPORT HF_TOKE=xxxx" >&2
    exit 1
fi

if [[ ! -f "training/model/network_epoch_200.pth" ]]; then
    echo "❌ Error: The trained model could not be found, please download it and extract it into training/model"
    exit 1
fi

# Run slide conversion
echo "--- Running slide conversion ---"
docker-compose -f pyramid_images/dockerfiles/docker-compose.yml run pyramid bash convert_tiff.sh examples/ output/slides/
echo "--- Running slide conversion, completed. ---"

# Run feature extraction
echo "--- Running feature extraction ---"
docker-compose -f feature_extraction/dockerfiles/docker-compose.yml run hopt1 bash scripts/extract_features_hopt-1.sh output/slides output/features
echo "--- Running feature extraction, completed. ---"

# Run inference
echo "--- Running inference ---"
docker-compose -f training/dockerfiles/docker-compose.yml run REG2025 bash bash_scripts/do_external_inference.sh output/features/trident_processed/20x_224px_0px_overlap/features_hoptimus1/ output/prediction
echo "--- Running inference, completed. ---"
