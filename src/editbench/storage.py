import json
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from .datasets import digest, file_digest


def write_json(path, value):
    write_text(
        path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def write_text(path, value):
    _atomic(path, lambda temporary: temporary.write(value.encode("utf-8")))


def write_image(path, image):
    _atomic(path, lambda temporary: image.save(temporary, format="PNG"))


def _atomic(path, write):
    path = Path(path)
    with NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def tree_digest(path):
    root = Path(path)
    files = {
        file.relative_to(root).as_posix(): file_digest(file)
        for file in sorted(root.rglob("*.py"))
    }
    return digest(files)


def git_state(path):
    if not path or not (Path(path) / ".git").exists():
        return None
    git = ["git", "-C", str(path)]
    revision = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    )
    changes = subprocess.run(
        [*git, "status", "--porcelain", "--untracked-files=no"],
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "tracked_changes": changes.stdout.splitlines()
        if changes.returncode == 0
        else None,
        "content_sha256": tree_digest(path),
    }
