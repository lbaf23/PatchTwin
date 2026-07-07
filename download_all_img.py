import subprocess
import argparse
import sys
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import load_dataset


def format_image_tag(instance_id: str) -> str:
    # tag format: swebench/sweb.eval.x86_64.astropy_1776_astropy-12907:latest
    return f"""swebench/sweb.eval.x86_64.{instance_id.replace("__", "_1776_")}:latest"""


def check_image_exists(image_name: str) -> bool:
    """
    Check if a docker image exists locally using 'docker image inspect'.
    Returns True if exists, False otherwise.
    """
    try:
        subprocess.run(
            ["docker", "image", "inspect", image_name],
            check=True,
            stdout=subprocess.DEVNULL,  # Suppress output
            stderr=subprocess.DEVNULL   # Suppress errors
        )
        return True
    except subprocess.CalledProcessError:
        return False


def load_selected_instance_ids(instance_ids_file: str) -> set[str]:
    try:
        with open(instance_ids_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Failed to load instance ids file: {e}")
        sys.exit(1)

    if not isinstance(data, list) or not all(isinstance(item, str) for item in data):
        print("Instance ids file must be a JSON array of strings.")
        sys.exit(1)

    return set(data)


def pull_single_image(instance_id: str, index: int, total: int) -> str:
    image_name = format_image_tag(instance_id)

    if check_image_exists(image_name):
        print(f"⏩ Skipped [{index}/{total}]: Image already exists ({image_name})")
        return "skipped"

    print(f"[{index}/{total}] pulling: {image_name}")

    try:
        subprocess.run(
            ["docker", "pull", image_name],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print(f"✅ Succeed: {instance_id}")
        return "success"
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed: {image_name}")
        print(e.stderr.strip())
        return "failed"


def pull_images(
    dataset_name: str,
    split: str,
    instance_ids_file: str | None = None,
    parallel: int = 1,
):
    print(f"Load dataset: {dataset_name} ({split})...")
    try:
        dataset = load_dataset(dataset_name, split=split)
    except Exception as e:
        print(f"Dataset load failed: {e}")
        sys.exit(1)

    selected_instance_ids = None
    if instance_ids_file:
        selected_instance_ids = load_selected_instance_ids(instance_ids_file)
        dataset = [item for item in dataset if item["instance_id"] in selected_instance_ids]
        print(f"Filter by {instance_ids_file}, keep {len(dataset)} instances.")

    total = len(dataset)
    print(f"Total {total} instances, start pulling with parallel={parallel} ...")

    success_count = 0
    fail_count = 0
    skipped_count = 0

    try:
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = [
                executor.submit(pull_single_image, item["instance_id"], i + 1, total)
                for i, item in enumerate(dataset)
            ]

            for future in as_completed(futures):
                status = future.result()
                if status == "success":
                    success_count += 1
                elif status == "failed":
                    fail_count += 1
                elif status == "skipped":
                    skipped_count += 1
    except KeyboardInterrupt:
        print("\nUser interrupt")

    print("\n" + "=" * 30)
    print(f"Finished")
    print(f"Succeed: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Skipped: {skipped_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="princeton-nlp/SWE-bench_Verified")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--instance_ids_file",
        type=str,
        default=None,
        help="Optional JSON file containing a list of instance_id values to download.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of images to download in parallel.",
    )
    args = parser.parse_args()

    if args.parallel < 1:
        parser.error("--parallel must be >= 1")

    pull_images(
        dataset_name=args.dataset_name,
        split=args.split,
        instance_ids_file=args.instance_ids_file,
        parallel=args.parallel,
    )
