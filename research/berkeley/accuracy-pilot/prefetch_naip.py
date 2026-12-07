"""Populate the existing NAIP cache using the host's trusted system curl."""
import argparse
from pathlib import Path
import subprocess

from sites import SITES
from worldblox import survey
from worldblox.grid import Grid


def system_fetch(url, path):
    if path.is_file():
        return path.read_bytes()
    payload = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
        "--max-time", "30", "--user-agent", survey.USER_AGENT, url,
    ])
    survey._atomic_bytes(path, payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    # Scoped to this script. Retain the existing NAIP query, format validation and provenance.
    survey._fetch = system_fetch
    for label, bounds in SITES.items():
        _, _, info = survey._photograph(Grid(bounds), args.cache / "worldblox/survey")
        print(label, info["sha256"], flush=True)
