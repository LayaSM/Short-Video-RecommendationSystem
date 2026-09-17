"""
Downloads and unpacks the KuaiRec dataset (https://kuairec.com/).

KuaiRec is distributed as a zip of CSVs (small_matrix.csv, big_matrix.csv,
item_categories.csv, user_features.csv, item_daily_features.csv, social_network.csv).
The `small_matrix` is a fully-observed dense user-item watch-ratio matrix —
useful as a clean eval set — while `big_matrix` is the large sparse
interaction log used for training.

Usage:
    python data/download_kuairec.py --out data/KuaiRec
"""
import argparse
import pathlib
import sys
import zipfile

# Public download link changes occasionally — check https://kuairec.com/ for
# the current one before running this. Keeping it as a constant here (rather
# than hardcoding it fully) so it's obvious where to update it.
KUAIREC_INFO_URL = "https://kuairec.com/"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/KuaiRec"))
    parser.add_argument(
        "--zip-path",
        type=pathlib.Path,
        default=None,
        help="Path to an already-downloaded KuaiRec zip, if you grabbed it manually.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    if args.zip_path is None:
        print(
            f"No --zip-path given. Grab the dataset zip from {KUAIREC_INFO_URL} "
            "(Google Drive link on that page) and re-run with:\n"
            f"  python data/download_kuairec.py --out {args.out} --zip-path <path-to-zip>",
            file=sys.stderr,
        )
        sys.exit(1)

    with zipfile.ZipFile(args.zip_path) as zf:
        zf.extractall(args.out)
    print(f"Extracted KuaiRec to {args.out}")


if __name__ == "__main__":
    main()
