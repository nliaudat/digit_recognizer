"""run.json: what is needed to repeat a training run, and what it gave."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from glob import glob
from importlib import metadata

import config as params

_PACKAGES = ("tensorflow", "keras", "numpy", "opencv-python", "opencv-python-headless",
             "tensorflow-model-optimization", "onnx", "onnx2tf", "esp-ppq", "torch")
_CODE = ("*.py", "config/*.py", "models/*.py", "utils/*.py", "benchmark/*.py")


def _git(*args):
    try:
        out = subprocess.run(["git", "-c", "safe.directory=*", *args],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.rstrip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def code_state():
    """Commit, uncommitted files, and a digest of the Python code (works without git)."""
    digest = hashlib.sha256()
    for pattern in _CODE:
        for path in sorted(glob(pattern)):
            with open(path, "rb") as f:
                content = f.read().replace(b"\r\n", b"\n")
            digest.update(path.replace(os.sep, "/").encode() + b"\0" + content)
    changes = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": None if changes is None else changes.splitlines(),
        "code_sha256": digest.hexdigest()[:16],
    }


def settings():
    """Every setting in config, as it is now."""
    return {k: getattr(params, k) for k in sorted(dir(params)) if k.isupper() and not k.startswith("_")}


def versions():
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for package in _PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return found


def gpu_names():
    import tensorflow as tf
    names = []
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            names.append(tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name))
        except Exception:
            names.append(gpu.name)
    return names


class RunRecord:
    """Writes run.json at once, so that a run that dies leaves its settings behind."""

    def __init__(self, training_dir):
        self.path = os.path.join(training_dir, "run.json")
        self._start = datetime.now()
        self.data = {
            "status": "running",
            "started": self._start.isoformat(timespec="seconds"),
            "command": sys.argv,
            "training_seed": params.TRAINING_SEED,
            "split_seed": params.SHUFFLE_SEED,
            **code_state(),
            "versions": versions(),
            "gpu": gpu_names(),
            "settings": settings(),
        }
        self.write()

    def update(self, **values):
        self.data.update(values)
        self.write()

    def finish(self, status, **values):
        """status: completed, failed or interrupted."""
        now = datetime.now()
        self.update(status=status, finished=now.isoformat(timespec="seconds"),
                    total_seconds=round((now - self._start).total_seconds()),
                    settings=settings(), **values)

    def write(self):
        partial = self.path + ".tmp"
        with open(partial, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, default=str)
        os.replace(partial, self.path)
