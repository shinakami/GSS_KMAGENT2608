"""Install dependencies only when the tested dependency inputs change."""

from __future__ import annotations

import hashlib
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
CONSTRAINTS = ROOT / "constraints.txt"
STAMP = Path(sys.prefix) / ".bdbu_requirements.sha256"


def dependency_identity() -> str:
    digest = hashlib.sha256()
    digest.update(sys.version.encode())
    digest.update(platform.platform().encode())
    for path in (REQUIREMENTS, CONSTRAINTS):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    identity = dependency_identity()
    if STAMP.is_file() and STAMP.read_text(encoding="ascii").strip() == identity:
        print("Dependencies are already synchronized.")
        return 0
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-r",
        str(REQUIREMENTS),
        "-c",
        str(CONSTRAINTS),
    ]
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode:
        return int(completed.returncode)
    STAMP.write_text(identity, encoding="ascii")
    print("Dependencies synchronized with the tested constraints.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
