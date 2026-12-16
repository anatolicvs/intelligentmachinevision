"""Read a log file (train.csv, eval.csv) that a training process may still write."""
import csv


def float_rows(path):
    """The complete rows of a log file as {column: number}; empty cells are left out.

    A file in writing can end in a line that is not complete. The reader skips a line without its line end,
    a line with a wrong number of fields and a line that holds a value that is no number.
    """
    with open(path, newline="") as f:
        lines = [line for line in f if line.endswith("\n") and "\0" not in line]
    rows = []
    for r in csv.DictReader(lines):
        if None in r or None in r.values():  # more fields than the header, or fewer
            continue
        try:
            rows.append({k: float(v) for k, v in r.items() if v != ""})
        except ValueError:
            continue
    return rows
