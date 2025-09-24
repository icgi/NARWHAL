#!/bin/bash

# Exit on error
set -e

# Check input arguments
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 input_file_list.txt|input_directory output_directory"
    exit 1
fi

INPUT_PATH="$1"
OUTPUT_DIR="$2"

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

# Check if output directory exists
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Warning: Output directory '$OUTPUT_DIR' does not exist, creating it."
    mkdir -p "$OUTPUT_DIR"
fi

# Iterate over the filepaths
while IFS= read -r file_path; do
    [ -z "$file_path" ] && continue  # skip empty lines
    echo "Processing: ${file_path}"
    BASENAME=$(basename "${file_path}")
    TMP_INPUT="/tmp/$BASENAME"
    TMP_OUTPUT="/tmp/${BASENAME}.pyramid"
    FINAL_OUTPUT="${OUTPUT_DIR}/$BASENAME"
    if [ -e "${FINAL_OUTPUT}.t" ]; then
        echo "File $FINAL_OUTPUT exists, skipping ..."
        continue
    else
        # Copy input file to /tmp
        cp "$file_path" "$TMP_INPUT"

        # Run vips to create a tiled pyramid image
        vips tiffsave "$TMP_INPUT" "$TMP_OUTPUT" --tile --pyramid --compression jpeg

        # Copy the output file back to the output directory
        cp "$TMP_OUTPUT" "$FINAL_OUTPUT"

        echo "Tiled pyramid TIFF created at $FINAL_OUTPUT"
    fi
done < "$FILE_LIST"

# Clean up temp list if we created one
if [ -d "$INPUT_PATH" ]; then
    rm -f "$FILE_LIST"
fi

