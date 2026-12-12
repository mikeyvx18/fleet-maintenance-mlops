from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "project/data"
VERSIONS = ROOT / "dataset_versions"

for name in ["history", "batches"]:
    if not (SOURCE / name).is_dir():
        raise FileNotFoundError(
            f"Missing course data directory: {name}"
        )

snapshots = {
    "history_v1": ["history"],
    "full_v2": ["history", "batches"]
}

for version, folders in snapshots.items():
    destination = VERSIONS / version
    metadata = VERSIONS / f"{version}.dvc"

    if not metadata.exists():
        raise FileNotFoundError(
            f"Missing DVC metadata: {version}.dvc"
        )

    expected = metadata.read_bytes()

    if not destination.exists():
        for folder in folders:
            shutil.copytree(
                SOURCE / folder,
                destination / folder
            )

    try:
        subprocess.run(
            ["dvc", "add", str(destination)],
            cwd=ROOT,
            check=True
        )

        if metadata.read_bytes() != expected:
            raise RuntimeError(
                f"Dataset version mismatch: {version}"
            )
    finally:
        if not metadata.exists() or metadata.read_bytes() != expected:
            metadata.write_bytes(expected)

    print(f"Verified dataset version: {version}")

print("ALL DATASET VERSIONS VERIFIED")
