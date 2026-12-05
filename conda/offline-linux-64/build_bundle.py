"""Assemble the locked Linux offline bundle on an internet-connected builder."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
CONDA_FORGE = "https://conda.anaconda.org/conda-forge"
PART_SIZE = 20 * 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(record: dict, work: Path) -> Path:
    name = record["filename"]
    target = work / name
    if name.startswith("ribofunc-v0-"):
        shutil.copyfile(HERE.parent / "channel" / "noarch" / name, target)
    else:
        with urlopen(f"{CONDA_FORGE}/{record['subdir']}/{name}", timeout=120) as response:
            with target.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
    if target.stat().st_size != record["size"] or sha256(target) != record["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {name}")
    return target


def build(output: Path) -> None:
    lock = json.loads((HERE / "packages.lock.json").read_text(encoding="utf-8"))
    packages = lock["packages"]
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")

    with tempfile.TemporaryDirectory(prefix="ribofunc-bundle-") as tmp:
        work = Path(tmp)
        with ThreadPoolExecutor(max_workers=6) as pool:
            archives = list(pool.map(lambda record: collect(record, work),
                                     [lock["micromamba"], *packages]))
        manifest = work / "packages.sha256"
        manifest.write_text(
            "".join(f"{entry['sha256']}  {entry['filename']}\n" for entry in packages),
            encoding="ascii",
        )
        tar_path = work / "packages.tar"
        with tarfile.open(tar_path, "w") as archive:
            for path in [*archives, manifest]:
                info = archive.gettarinfo(str(path), arcname=path.name)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with path.open("rb") as stream:
                    archive.addfile(info, stream)

        parts = []
        with tar_path.open("rb") as stream:
            while data := stream.read(PART_SIZE):
                path = output / f"packages.tar.part-{len(parts):02d}"
                path.write_bytes(data)
                parts.append(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n")
        (output / "parts.sha256").write_text("".join(parts), encoding="ascii")
        print(f"Built {len(parts)} parts containing {len(packages)} packages and Micromamba.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
