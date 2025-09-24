#!/usr/bin/env python3
"""
check_corner_artifacts.py
Detect images whose corner pixels are “red/pink-ish” instead of plain white/grey.

Usage:
    python check_corner_artifacts.py <folder> [--ext .tif .png ...]

Exit status is 0 when all images are clean, 1 if *any* issues were found.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from PIL import PngImagePlugin

from openslide import OpenSlide

LARGE_ENOUGH_NUMBER = 1000
PngImagePlugin.MAX_TEXT_CHUNK = LARGE_ENOUGH_NUMBER * (1024**2)


def is_redish(
    rgb: tuple[int, int, int], white_threshold: int = 240, chroma_threshold: int = 30
) -> bool:
    """
    Heuristic: return True if pixel looks red/pink rather than white/grey.

    * White/grey ⇒ all channels high & similar (difference < chroma_threshold).
    * Red/pink   ⇒ R channel dominant and reasonably bright.
    """
    r, g, b = rgb
    # Quickly rule out near-white / light-grey
    if max(rgb) > white_threshold and max(rgb) - min(rgb) < chroma_threshold:
        return False
    # “Red-ish” if R is clearly greater than G & B
    return r > 150 and r > g + 20 and r > b + 20


def has_bad_corner(path: Path) -> bool:
    """Open image and test its four extreme corner pixels."""
    if path.suffix not in [".png", ".jpg"]:
        # Extract with openslide
        slide = OpenSlide(str(path))
        im = slide.get_thumbnail((222, 222))  # Get a thumbnail for speed
    else:
        with Image.open(path) as im:
            im = im.convert("RGB")  # force 3-channel RGB

    w, h = im.size
    coords = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    return any(is_redish(im.getpixel(c)) for c in coords)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Flag images whose corner pixels are red/pink instead of white/grey."
    )
    parser.add_argument(
        "folder", type=Path, help="Folder to scan (searched recursively)"
    )
    parser.add_argument(
        "--ext",
        nargs="*",
        default=[".svs", ".tif", ".tiff", ".png", ".jpg", ".jpeg"],
        help="File extensions to include (case-insensitive)",
    )
    args = parser.parse_args(argv)

    if not args.folder.is_dir():
        sys.exit("Error: given folder does not exist or is not a directory.")

    # Collect candidate files
    wanted = {e.lower() for e in args.ext}
    files = [p for p in sorted(args.folder.rglob("*")) if p.suffix.lower() in wanted]

    if not files:
        sys.exit("No image files found with the specified extensions.")

    bad_files: list[Path] = []

    for f in tqdm(files, desc="Inspecting images", unit="img"):
        try:
            if has_bad_corner(f):
                bad_files.append(f)
        except Exception as exc:
            tqdm.write(f"⚠️  Skipped {f} ({exc})")

    # ---- summary ----
    print("\n=== Corner-pixel check summary ===")
    print(f"Total images scanned : {len(files)}")
    print(f"Images flagged       : {len(bad_files)}")
    if bad_files:
        print("\nFiles with red/pink corners:")
        for fp in bad_files:
            print("  •", fp)

    # Exit code for CI / scripts
    sys.exit(0 if not bad_files else 1)


if __name__ == "__main__":
    main()
