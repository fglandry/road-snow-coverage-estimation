"""Download images from the `road-cameras-dataset` S3 bucket to disk.

Uses the default AWS credential chain (e.g. credentials set via
`aws configure`, environment variables, or a --profile). Objects are
mirrored under --dest using their S3 key as the relative path, downloaded in
parallel, and already-downloaded files (same size as remote) are skipped so
the script can be safely re-run to resume an interrupted pull.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import os
from tqdm import tqdm

BUCKET = "road-cameras-dataset"


def list_objects(s3, bucket, prefix):
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith("/"):  # skip folder placeholder keys
                yield obj


def download_one(s3, bucket, key, size, dest_root):
    dest_path = dest_root / key
    if dest_path.exists() and dest_path.stat().st_size == size:
        return
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    s3.download_file(bucket, key, str(tmp_path))
    tmp_path.rename(dest_path)

def download(s3, dest_root, args, prefix):
    objects = list(list_objects(s3, args.bucket, prefix))
    if len(objects) < 1:
        raise Exception()
    # print(f"Found {len(objects)} objects under s3://{args.bucket}/{prefix}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                download_one, s3, args.bucket, obj["Key"], obj["Size"], dest_root
            ): obj["Key"]
            for obj in objects
        }
        errors = []
        for future in tqdm(as_completed(futures), total=len(futures), unit="file"):
            key = futures[future]
            try:
                future.result()
            except Exception as e:
                errors.append((key, e))

    if errors:
        print(f"\n{len(errors)} downloads failed:")
        for key, e in errors:
            print(f"  {key}: {e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=BUCKET, help="S3 bucket name")
    parser.add_argument(
        "--prefix", default="", help="Only pull keys under this prefix/folder"
    )
    parser.add_argument(
        "--dest",
        default=str(Path(__file__).resolve().parent.parent / "dataset" / "dataset"),
        help="Local directory to mirror the bucket into",
    )
    parser.add_argument(
        "--workers", type=int, default=16, help="Number of parallel downloads"
    )
    parser.add_argument(
        "--profile", default=None, help="Named AWS CLI profile to use (optional)"
    )
    args = parser.parse_args()

    dest_root = Path(args.dest)
    dest_root.mkdir(parents=True, exist_ok=True)

    session = boto3.Session(profile_name=args.profile)
    s3 = session.client("s3")

    annotated_cameras_path = str(dest_root).rsplit("/", 1)[0] + "/" + "annotated"
    list_annotations = [
        f for f in os.listdir(annotated_cameras_path)
        if os.path.isfile(os.path.join(annotated_cameras_path, f))
    ]
    list_already_downloaded = [str(p).rsplit("/", 1)[-1] \
                               for p in dest_root.iterdir() if p.is_dir()]

    for annotated_path in list_annotations:
        prefix = "cam" + annotated_path.split("cam", 1)[-1]
        prefix = prefix.rsplit("_", 1)[0]
        if prefix in list_already_downloaded:
            continue
        download(s3, dest_root, args, prefix)


if __name__ == "__main__":
    main()
