#!/bin/bash

# Exit on error
set -e 

# Check input arguments
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 input_file_list.txt output_directory"
    exit 1
fi

INPUT_PATH="$1"
OUTPUT_DIR="$2"
WSI_DIR=/tmp/wsis
PROCESSED_DIR=/tmp/trident_processed

# Check if input is a file or directory
if [ -f "$INPUT_PATH" ]; then
    FILE_LIST="$INPUT_PATH"
elif [ -d "$INPUT_PATH" ]; then
    # Create a temporary file list of all TIFF files in the folder
    FILE_LIST=$(mktemp)
    find "$INPUT_PATH" -type f \( -iname "*.tif" -o -iname "*.tiff" \) > "$FILE_LIST"
else
    echo "Error: Input '$INPUT_PATH' is neither a file nor a directory."
    exit 2
fi

# --slide_encoder prism --patch_size 224 --mag 20
MODEL=hoptimus1
MAG=20
PATCH_SIZE=224

# Check if output directory exists
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Warning: Output directory '$OUTPUT_DIR' does not exist. Creating..."
    mkdir -p "${OUTPUT_DIR}"
fi

mkdir -p $WSI_DIR
mkdir -p $PROCESSED_DIR

# Iterate over the filepaths
existing_results=0
files_to_process=0
while IFS= read -r file_path; do
    echo "Processing: ${file_path}"
    BASENAME=$(basename "${file_path}")
    STEM="${BASENAME%.*}"
    TMP_INPUT="${WSI_DIR}/${BASENAME}"
    FINAL_OUTPUT="${OUTPUT_DIR}/trident_processed/${MAG}x_${PATCH_SIZE}px_0px_overlap/features_${MODEL}/$STEM.h5"

    # Copy input file to /tmp
    if [ ! -e "$FINAL_OUTPUT" ]; then
	 echo "Could not find ${FINAL_OUTPUT}"
	 echo "Copying $file_path -> $WSI_DIR"
   	 cp "$file_path" "$TMP_INPUT"

   	 # Fix magnification assuming 20x
   	 tiffset -s 282 50800 "$TMP_INPUT"
   	 tiffset -s 283 50800 "$TMP_INPUT"
   	 tiffset -s 296 2 "$TMP_INPUT"
	 files_to_process=$((files_to_process + 1))
    else
	 echo "Result '${FINAL_OUTPUT}' exists, skipping"
	 existing_results=$((existing_results +1))
    fi
done < "$FILE_LIST"

if [ $existing_results -gt 0 ]; then
    echo "Found ${existing_results} existing results."
fi

if [ $files_to_process -gt 0 ]; then 
    # Run analysis
    python /workspace/trident/run_batch_of_slides.py --task seg --wsi_dir $WSI_DIR --job_dir $PROCESSED_DIR --gpu 0 --segmenter hest
    python /workspace/trident/run_batch_of_slides.py --task coords --wsi_dir $WSI_DIR --job_dir $PROCESSED_DIR --mag $MAG --patch_size $PATCH_SIZE --overlap 0
    python /workspace/trident/run_batch_of_slides.py --task feat --wsi_dir $WSI_DIR --job_dir $PROCESSED_DIR --patch_encoder $MODEL --mag $MAG --patch_size $PATCH_SIZE --reader_type openslide
    
    echo "Copying results to ${OUTPUT_DIR}"
    rsync -av $PROCESSED_DIR $OUTPUT_DIR
else
    echo "No more files to process."
fi

echo "Removing temp directory"
rm -rf $WSI_DIR
rm -rf $PROCESSED_DIR

# Clean up temp list if we created one
if [ -d "$INPUT_PATH" ]; then
    rm -f "$FILE_LIST"
fi
