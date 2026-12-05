"""Build the RiboFunc v0 noarch package with Conda's archive library."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from conda_package_handling.api import create


ROOT = Path(__file__).resolve().parents[1]
NAME = "ribofunc-v0"
VERSION = "0.0.0"
ENTRY_POINT = "ribofunc-v0 = ribofunc_sh2.cli:main"
DEPENDENCIES = ["python >=3.12,<3.13", "numpy ==2.5.5", "pytorch 2.6.0 cpu*"]
CHANNEL = ROOT / "conda" / "channel"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build() -> Path:
    channel = CHANNEL / "noarch"
    channel.mkdir(parents=True, exist_ok=True)
    artifact = channel / f"{NAME}-{VERSION}-0.conda"
    index = {
        "name": NAME,
        "version": VERSION,
        "build": "0",
        "build_number": 0,
        "subdir": "noarch",
        "noarch": "python",
        "depends": DEPENDENCIES,
    }

    with tempfile.TemporaryDirectory(prefix="ribofunc-conda-") as tmp:
        work = Path(tmp)
        source = work / "source"
        shutil.copytree(
            ROOT / "source", source,
            ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__", "*.pyc"),
        )
        wheels = work / "wheels"
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", str(source), "--no-deps",
             "--no-build-isolation", "--ignore-requires-python", "--wheel-dir", str(wheels)],
            check=True,
        )
        (wheel,) = wheels.glob("ribofunc_sh2-*-py3-none-any.whl")
        prefix = work / "prefix"
        with ZipFile(wheel) as archive:
            archive.extractall(prefix / "site-packages")

        model = prefix / "share" / NAME / "model_bundle"
        shutil.copytree(ROOT / "model_bundle", model)
        sys.path.insert(0, str(prefix / "site-packages"))
        try:
            from ribofunc_sh2.bundle import ModelBundle

            ModelBundle(model).verify()
        finally:
            sys.path.pop(0)
        files = sorted(
            path.relative_to(prefix).as_posix()
            for path in prefix.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        )

        info = prefix / "info"
        info.mkdir()
        write_json(info / "index.json", index)
        write_json(info / "link.json", {
            "package_metadata_version": 1,
            "noarch": {"type": "python", "entry_points": [ENTRY_POINT]},
        })
        write_json(info / "paths.json", {
            "paths_version": 1,
            "paths": [
                {
                    "_path": name,
                    "path_type": "hardlink",
                    "sha256": hashlib.sha256((prefix / name).read_bytes()).hexdigest(),
                    "size_in_bytes": (prefix / name).stat().st_size,
                }
                for name in files
            ],
        })
        (info / "files").write_text("\n".join(files) + "\n", encoding="utf-8")
        metadata = ["info/index.json", "info/link.json", "info/paths.json", "info/files"]
        create(str(prefix), files + metadata, artifact.name, out_folder=str(work))
        shutil.copyfile(work / artifact.name, artifact)

    package_bytes = artifact.read_bytes()
    record = {
        **index,
        "md5": hashlib.md5(package_bytes, usedforsecurity=False).hexdigest(),
        "sha256": hashlib.sha256(package_bytes).hexdigest(),
        "size": len(package_bytes),
    }
    write_json(channel / "repodata.json", {
        "info": {"subdir": "noarch"},
        "packages": {},
        "packages.conda": {artifact.name: record},
        "removed": [],
        "repodata_version": 1,
    })
    return artifact


if __name__ == "__main__":
    print(build())
