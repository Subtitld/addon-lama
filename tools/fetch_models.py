#!/usr/bin/env python3
"""Download the model files into models/, pinned by revision and sha256.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    python tools/fetch_models.py           # what is missing or wrong
    python tools/fetch_models.py --check   # fails unless every file is there and right

The models are too large for git; every build (tools/build_linux.sh, the release workflow,
tools/build_haiku.py) fetches them first. A file already there with the right sha256 is kept.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
REPOSITORY = 'Carve/LaMa-ONNX'
REVISION = 'c3c0c9e468934d62e79c329e35d82dd09ff8c444'
FOLDER = ''
# (file, bytes, sha256)
FILES = [
    ('lama_fp32.onnx', 208044816, '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6'),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def good(path: Path, size: int, expected: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == expected


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--check', action='store_true', help='only check, download nothing')
    args = parser.parse_args(argv)
    MODELS.mkdir(exist_ok=True)
    bad = []
    for name, size, expected in FILES:
        path = MODELS / name
        if good(path, size, expected):
            continue
        if args.check:
            bad.append(name)
            continue
        url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FOLDER}{name}'
        print(f'fetching {url}', file=sys.stderr)
        part = path.with_suffix(path.suffix + '.part')
        with urllib.request.urlopen(url, timeout=120) as response, open(part, 'wb') as handle:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
        if not good(part, size, expected):
            part.unlink(missing_ok=True)
            raise SystemExit(f'FATAL: {name} from {url} is not the file this release pins')
        part.replace(path)
    if bad:
        raise SystemExit('FATAL: missing or wrong in models/: ' + ', '.join(bad))
    print(f'models/: {len(FILES)} files, all as pinned', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
