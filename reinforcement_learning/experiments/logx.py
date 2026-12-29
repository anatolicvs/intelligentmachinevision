"""Write and read the two files of each run: config.json and progress.txt.

This is a small copy of the Spinning Up output format (page "Experiment Outputs"):
- config.json: every keyword argument of the run, for record keeping only.
- progress.txt: tab-separated values, one header line, one row per epoch.
"""

import json
import math
from pathlib import Path


def convert_json(obj):
    """Return a JSON-safe copy of OBJ. A function or class becomes "module:name"."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): convert_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_json(v) for v in obj]
    if callable(obj) and hasattr(obj, "__qualname__"):
        return f"{getattr(obj, '__module__', '?')}:{obj.__qualname__}"
    if hasattr(obj, "item"):  # a NumPy or torch scalar
        try:
            return obj.item()
        except (TypeError, ValueError):
            pass
    return str(obj)


def save_config(config, output_dir):
    """Write CONFIG to OUTPUT_DIR/config.json and return the path."""
    path = Path(output_dir) / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(convert_json(config), indent=4, sort_keys=True) + "\n")
    return path


def _fmt(value):
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6g}"
    return str(value)


class ProgressLogger:
    """Append one row per epoch to OUTPUT_DIR/progress.txt.

    The first call of log() fixes the columns. Each later row must have
    the same columns in the same order.
    """

    def __init__(self, output_dir, exp_name=None, fname="progress.txt"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / fname
        if self.path.exists():
            print(f"[logx] {self.path} exists. The logger writes a new file.")
        self.exp_name = exp_name
        self.columns = None
        self._file = open(self.path, "w")

    def log(self, **row):
        if self.columns is None:
            self.columns = list(row)
            self._file.write("\t".join(self.columns) + "\n")
        elif list(row) != self.columns:
            raise ValueError(f"columns {list(row)} differ from the header {self.columns}")
        self._file.write("\t".join(_fmt(row[c]) for c in self.columns) + "\n")
        self._file.flush()
        print("  ".join(f"{k}={_fmt(v)}" for k, v in row.items()), flush=True)

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_progress(path):
    """Read a progress.txt file. Return {column: list of floats}."""
    lines = Path(path).read_text().splitlines()
    if not lines:
        return {}
    columns = lines[0].split("\t")
    data = {c: [] for c in columns}
    for line in lines[1:]:
        if not line.strip():
            continue
        for c, cell in zip(columns, line.split("\t")):
            data[c].append(float(cell))
    return data
