#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "This bundle requires Linux x86_64." >&2
    exit 1
fi
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
if [[ $glibc != 'glibc '* ]] ||
   [[ $(printf '%s\n' 2.28 "${glibc#glibc }" | sort -V | head -n 1) != 2.28 ]]; then
    echo "This bundle requires glibc 2.28 or later." >&2
    exit 1
fi
if (( $# > 1 )); then
    echo "Usage: bash install.sh [installation-directory]" >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
bundle="$script_dir/bundle"
prefix=$(realpath -m -- "${1:-$HOME/.local/ribofunc-v0}")
if [[ -e "$prefix" || -L "$prefix" ]]; then
    echo "Choose a new installation directory: $prefix" >&2
    exit 1
fi
if [[ ! -f "$bundle/parts.sha256" ]]; then
    echo "Offline bundle is missing: $bundle/parts.sha256" >&2
    exit 1
fi

work=$(mktemp -d /tmp/ribofunc-v0.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT

(
    cd -- "$bundle"
    sha256sum --check --quiet parts.sha256
    mapfile -t parts < <(cut -c67- parts.sha256)
    cat -- "${parts[@]}" | tar -xf - -C "$work"
)
(
    cd -- "$work"
    sha256sum --check --quiet packages.sha256
    tar -xjf micromamba-2.10.0-0.tar.bz2 bin/micromamba
    {
        printf '%s\n' '@EXPLICIT'
        while read -r _ filename; do
            printf 'file://%s/%s\n' "$work" "$filename"
        done < packages.sha256
    } > explicit.txt
)

"$work/bin/micromamba" --no-rc --no-env create --offline --yes \
    --root-prefix "$work/mamba" --prefix "$prefix" --file "$work/explicit.txt"
printf 'RiboFunc installed at %s\n' "$prefix"
printf 'Verify: %q verify\n' "$prefix/bin/ribofunc-v0"
