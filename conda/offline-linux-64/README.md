# Linux x86-64 offline bundle

Run `bash conda/offline-linux-64/install.sh` from the repository root. See the [repository README](../../README.md) for installation and verification. The `bundle` directory contains the split archives and SHA-256 manifest.

`packages.lock.json` records the archive versions and hashes. `build_bundle.py` uses that lock to rebuild the bundle on a machine with internet access.
