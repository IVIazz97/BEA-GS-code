"""How a stage records what it was run with, and how it decides that an earlier result can be reused.

Every stage writes config.json as its last file. It holds the resolved arguments, the commit, the time and the configs of
the stages it was built from. A result is reused only if all of these still agree.
"""
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def make_config(args, inputs=None):
    root = Path(__file__).resolve().parents[1]

    def git(*command):
        result = subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    config = {**vars(args), "git_commit": git("rev-parse", "HEAD"), "git_modified": bool(git("status", "--porcelain", "-uno")),
              "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs": inputs or {}}
    return json.loads(json.dumps(config, default=str))


def write_config(folder, args, inputs=None):
    (Path(folder) / "config.json").write_text(json.dumps(make_config(args, inputs), indent=1))


def read_config(folder):
    path = Path(folder) / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"{folder} is not a finished stage: it has no config.json")
    return json.loads(path.read_text())


def check_config(config, wanted, inputs, where):
    """Raise if the stored `config` was made with other settings than `wanted` or from other `inputs`."""
    def same(a, b):
        return a == b or (isinstance(a, str) and isinstance(b, str) and a and b and os.path.realpath(a) == os.path.realpath(b))

    wanted = json.loads(json.dumps(wanted, default=str))
    different = [f"{k}: {config.get(k)!r} there, {v!r} now" for k, v in wanted.items() if not same(config.get(k), v)]
    stored = config.get("inputs", {})
    different += [f"its input '{k}' was made again since" for k, v in (inputs or {}).items() if stored.get(k) != v]
    if different:
        raise ValueError(f"{where} exists, but it was made differently. Delete it or use another output folder.\n  " + "\n  ".join(different))
