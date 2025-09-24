

# REG2025 - NARWHAL
<img src="images/narwhal.png">

## *N*ext-generation *A*utomated *R*eporting for *W*hole-slide *H*istopathology Images with *A*I-enhanced *L*earning

This README describes how to use the provided code for feature extraction and pyramid image creation, training, and inference.

## Table of Contents
- [Quick start](#quick-start)
- [Pyramid Image Creation](#pyramid-image-creation)
- [Feature Extraction](#feature-extraction)
- [Training](#training)
- [Run inference](#run-inference)
- [File Structure](#file-structure)

---

## Quick start

We have a provided a single script to run the complete pipepline. The pipeline converts tiff images to pyramid images, extracts features, and run's inference.

**Note:**
    
Before running, the pipeline you must download the final [model](https://github.com/icgi/NARWHAL/releases/download/v1/REG2025_final_model.zip) hosted on GitHub and unzip it in `training/model` and set your `HF_TOKEN` with access to `bioptimus/H-optimus-1` repo.

```sh
bash run_pipeline.sh
```

For more details see the sections below.

---

## Pyramid Image Creation

We use `libvips` to convert the provided tiff images to pyramid tiff images to make reading the images more efficient.

**Location:** `pyramid_images/`

### Docker Setup
- **Dockerfile:** Defines the environment to convert images from single layer tiff images to pyramid tiff images.

### Usage
1. **Build the Docker image:**
	```sh
	cd pyramid_images/dockerfiles
	docker-compose build pyramid
	```
2. **Run the container:**
	```sh
	docker compose run pyramid
	```
	- Mounts the `pyramid_images` directory for access to scripts and data. Add additional volumes via docker-compose.yml or command line.

3. **Run conversion:**
    
    In the docker container run the `convert_tiff.sh` command to convert the files. You can provide a task input file with a filepath per line or a folder.

    Example data is provided in the examples directory.

    ```sh
	# Run as bash convert_tiff.sh <INPUT_FILE_OR_FOLDER> <OUTPUT_DIR>
	root@gpu-node:/REG2025# bash convert_tiff.sh examples/slides output/slides
	Processing: examples/PIT_01_10327_01.tiff
	Tiled pyramid TIFF created at output/slides/PIT_01_10327_01.tiff
    ```

---

## Feature Extraction

We use [mahmoodlab/triden](https://github.com/mahmoodlab/trident) to perform tissue segmentation and feature extraction using [bioptimus/h-optimus-1](https://huggingface.co/bioptimus/H-optimus-1).

**Location:** `feature_extraction/`

### Docker Setup
- **Dockerfile:** Defines the environment for feature extraction.
- **docker-compose.yml:** Optional, for orchestrating multi-container setups.

### Usage
1. **Build the Docker image:**

    You must specify the `HF_TOKEN` to be able to build and run the image.

	```sh
	cd feature_extraction
    export HF_TOKEN=xxxx # Set to Huggingface token
	docker compose build
	```

2. **Run the container:**
	```sh
	docker compose run reg2025-feature-extraction:v1
	```
	- Mounts the current directory for access to scripts and data.

3. **Scripts:**
	- `scripts/extract_features_hopt-1.sh`: Main script for feature extraction.
	- `scripts/run_extraction_hopt-1.sbatch`: SLURM batch script for HPC environments.


### Example Command
```sh
bash scripts/extract_features_hopt-1.sh output/slides output/features
```

---

## Training

**Location:** `training/`

### Usage
1. **Build the Docker image:**

    Build the docker image for training:

	```sh
	cd training/dockerfiles

	docker compose build
	```

2. **Run the container:**
	```sh
	docker compose run REG2025
	```
	- Mounts the current directory for access to scripts and data.

3. **Scripts:**

    ### Run Training

    **Functionality:**
    - `src/train.py`  
        Trains and evaluates a model, and saves checkpoints.
    - `src/utils/save_embeddings.py`  
        Saves embeddings for an already trained model, given a checkpoint.

    **Note:**  
    Before running, edit the bash scripts to add necessary information, and fill in `src/conf/config.yaml` with these fields:
    ```yaml
    train_json_path: "PATH_TO_TRAIN_JSON.json"          # Path to train.json
    train_data_path: "PATH_TO_H_OPTIMUS_1_FEATURES"     # Features extracted with Trident
    experiment_path: "PATH_TO_EXPERIMENT_OUTPUT"        # Output directory for experiment
    ```

    Run the bash scripts in `training/bash_scripts` to train or evaluate a model. For quick code tests `train_dry_test.sh` can be used.
    
    ```sh
    # Train a model
    training/bash_scripts/train.sh

    # Fast training for testing
    training/bash_scripts/train_dry_test.sh  
    ```

    **Note:**
    Training requires >250GB of memory since all features are loaded into memory.

    ## Run inference

    We have provided example features data to run inference in `examples/features` directory.

    **Note:**
    Before running, the inference example you must download the final [model](https://github.com/icgi/NARWHAL/releases/download/v1/REG2025_final_model.zip) hosted on GitHub and unzip it in `training/model` and start the training docker container.
    
    ```shell
    # In the container check that the model is available
    root@gpu-node:/REG2025# ls /REG2025/model/
    config.yaml  idx_to_extraction.json  idx_to_site.json  idx_to_word.json  network_epoch_200.pth train.json

    # Run the external evaluation script
    root@gpu-node:/REG2025# bash bash_scripts/do_external_inference.sh
    Number of parameters: 58.52M

    Running prediction post-processing
    Total fixes made: 0
    Percentage of reports fixed: 0.00%
    Fixes per type:
    fix_in_situ: 0 times (0.00%)
    fix_note: 0 times (0.00%)
    partial_2: 0 times (0.00%)
    partial_3: 0 times (0.00%)
    partial_4: 0 times (0.00%)
    fix_grade_intermediate: 0 times (0.00%)
    fix_newline_dash: 0 times (0.00%)
    fix_single_dash: 0 times (0.00%)
    fix_space_at_end: 0 times (0.00%)
    fix_differentiated_space: 0 times (0.00%)

    Final predictions
    [
        {
            "id": "PIT_01_00002_01.tiff",
            "report": "Breast, core-needle biopsy;\n  Invasive carcinoma of no special type, grade I (Tubule formation: 2, Nuclear grade: 1, Mitoses: 1)"
        },
        {
            "id": "PIT_01_00082_01.tiff",
            "report": "Breast, core-needle biopsy;\n  Invasive carcinoma of no special type, grade I (Tubule formation: 3, Nuclear grade: 1, Mitoses: 1)"
        },
        {
            "id": "PIT_01_00086_01.tiff",
            "report": "Breast, sono-guided core biopsy;\n  Invasive carcinoma of no special type, grade II (Tubule formation: 3, Nuclear grade: 3, Mitoses: 1)"
        }
    ]
    Inference completed.
    ```

    After inference is complete the output will be saved in `/REG2025/model/test/decoder_predictions_external_fixed.json`.
    
---

## File Structure

- `pyramid_images/`: Pyramid image creation code.
- `feature_extraction/`: Feature extraction code.
- `training/`: Training and inference code.

---

For further details, see the individual scripts and Dockerfiles in each directory.
