"""Writes the generated documents of the lesson from the results files and from repo_map.py.

    pixi run --frozen -e pora python -m fundamentals.physics_priors.report --write    # MAP.md, READING_LIST.md, tables of README.md
    pixi run --frozen -e pora python -m fundamentals.physics_priors.report --check    # exit 1 when a document is stale
    pixi run --frozen -e pora python -m fundamentals.physics_priors.report --extract  # refresh results/catalog_extract.json

`--extract` needs the submodule of the catalog. The other commands read only files of this folder
and the results files of the mapped lessons.
"""

import argparse
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

from . import catalog, repo_map

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = HERE / "results"
EXTRACT = RESULTS / "catalog_extract.json"
STATS = RESULTS / "catalog_stats.json"
OURS = RESULTS / "physics_priors_results.json"
UPSTREAM = "https://github.com/TUM-AVS/survey-physics-embedded-robot-learning"
PAPER_URL = "https://arxiv.org/abs/2609.22319"
ROUTE_TITLES = {
    "encoded": "Physics-encoded: physics in the architecture",
    "informed": "Physics-informed: physics in the training loss",
    "guided": "Physics-guided: physics in the inputs, the data and the representations",
    "software": "Software tools",
}
STATE_WORDS = {"here": "Here", "new": "New in this lesson", "near": "Near", "gap": "Gap"}
LEARNER_NAMES = {"black_box": "Black box", "guided": "Guided: prior as an input", "encoded": "Encoded: prior plus network",
                 "informed": "Informed: prior in the loss", "lagrangian": "Lagrangian network"}


@functools.lru_cache(maxsize=None)
def load_json(path):
    return json.loads((REPO / path).read_text())


def lookup(number):
    """The value that a `repo_map.Number` names."""
    value = load_json(number.path)
    for key in number.keys:
        if isinstance(key, dict):
            found = [item for item in value if all(item.get(k) == v for k, v in key.items())]
            if len(found) != 1:
                raise KeyError(f"{number.path}: {key} selects {len(found)} items")
            value = found[0]
        else:
            value = value[key]
    return value


def shown(number):
    value = lookup(number)
    return number.form.format(value if "d" in number.form else value * number.scale)


def key_text(number):
    parts = []
    for key in number.keys:
        parts.append("[" + ", ".join(f"{k}={v}" for k, v in key.items()) + "]" if isinstance(key, dict) else str(key))
    return ".".join(parts)


def line_of(anchor):
    """Line number of the first line of the file that holds the pattern."""
    for number, line in enumerate((REPO / anchor.path).read_text(encoding="utf-8").splitlines(), 1):
        if anchor.pattern in line:
            return number
    raise LookupError(f"{anchor.path}: no line with {anchor.pattern!r}")


def relative(path):
    """A path of the repository, as a link target from this folder."""
    prefix = "fundamentals/physics_priors/"
    return path[len(prefix):] if path.startswith(prefix) else "../../" + path


def code_link(anchor):
    """A link to the line of code. A markdown file has no line anchors on the web, so its link has none."""
    line = line_of(anchor)
    mark = "" if anchor.path.endswith(".md") else f"#L{line}"
    return f"[`{anchor.path}:{line}`]({relative(anchor.path)}{mark})"


def lesson_link(folder):
    """A link to the README of the lesson. A lesson without a README links to its first code file of the map."""
    target = folder + "/README.md"
    if not (REPO / target).exists():
        target = next(a.path for row in repo_map.ROWS if row.lesson == folder for a in row.anchors)
    return f"[`{folder}/`]({relative(target)})"


def title_of(ref):
    """The title of a reference, with TeX math in the inline form of this repository."""
    title = re.sub(r"\$([^$]+)\$", r"$`\1`$", ref["title"])
    if not ref["link"]:
        return title
    if "$" in title:  # math inside link text does not render on the web
        return f"{title} ([link]({ref['link']}))"
    return f"[{title}]({ref['link']})"


# ----------------------------------------------------------------------------- the extract of the catalog

def make_extract(root=catalog.SURVEY):
    """The few facts of the catalog that the generated documents print: commit, heading lines, reference rows."""
    entries = catalog.by_key(catalog.load(root))
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    lines = (Path(root) / "README.md").read_text(encoding="utf-8").splitlines()
    headings = {row.heading: lines.index(row.heading) + 1 for row in repo_map.ROWS}
    references = {key: catalog.as_row(entries[key]) for key in repo_map.reference_keys()}
    return {"about": "Rows and line numbers from the catalog TUM-AVS/survey-physics-embedded-robot-learning "
                     "(Apache-2.0). Made by fundamentals/physics_priors/report.py --extract.",
            "commit": commit, "readme_lines": headings, "references": references}


def extract():
    return json.loads(EXTRACT.read_text())


def upstream_line(heading):
    data = extract()
    line = data["readme_lines"][heading]
    return f"[catalog README, line {line}]({UPSTREAM}/blob/{data['commit'][:7]}/README.md#L{line})"


def method_count(row, stats):
    family = stats["by_family"][row.family]
    if row.route == "software":
        return family["entries"]
    return family["method_groups"][row.group] if row.group else family["methods"]


def reference_line(key):
    ref = extract()["references"][key]
    return f"{title_of(ref)}. {ref['venue']}, {ref['year']}."


# ----------------------------------------------------------------------------- MAP.md

def filled(text, numbers):
    return text.format(*[shown(n) for n in numbers]) if numbers else text


def number_sources(numbers):
    files = []
    for n in numbers:
        if n.path not in files:
            files.append(n.path)
    out = []
    for path in files:
        keys = ", ".join(f"`{key_text(n)}`" for n in numbers if n.path == path)
        out.append(f"[`{path}`]({relative(path)}): {keys}")
    return "; ".join(out)


def render_map():
    stats = json.loads(STATS.read_text())
    rows = repo_map.ROWS
    states = {state: [r for r in rows if r.state == state] for state in repo_map.STATES}
    out = [
        "# Map: the Classes of the Survey in This Repository",
        "",
        "<!-- Generated by fundamentals/physics_priors/report.py from repo_map.py. Do not edit this file by hand. -->",
        "",
        f"Survey: Piccinini et al., \"Embedding Physics Priors in Robot Learning: A Survey\", [arXiv 2609.22319]({PAPER_URL}).",
        f"Catalog: [TUM-AVS/survey-physics-embedded-robot-learning]({UPSTREAM}/tree/{extract()['commit'][:7]}), Apache-2.0.",
        "Lesson with the two examples: [`README.md`](README.md). Reading list: [`READING_LIST.md`](READING_LIST.md).",
        "",
        "## 1. How to Read the Map",
        "",
        "The survey sorts each method by one question: where does the physics enter the learner?",
        f"This file takes the {len(rows) - 1} method classes and the software list of the survey.",
        "It looks for each one in this repository. Each class has one block with six parts.",
        "The parts are: the idea in simple words, the definition of the survey, and the code here.",
        "Then come the number that the code measured, the gap, and what to read.",
        "",
        "| State | Classes | Meaning |",
        "|---|---|---|",
    ]
    for state, meaning in repo_map.STATES.items():
        out.append(f"| {STATE_WORDS[state]} | {len(states[state])} | {meaning} |")
    out += [
        "",
        "Each number in this file comes from a results file. The row \"Measured\" names the file and the keys.",
        "Each count of methods comes from [`results/catalog_stats.json`](results/catalog_stats.json), which `catalog.py` writes.",
        "",
        "## 2. Overview",
        "",
        "| Class | Paper section | Methods in the catalog | State | Lesson |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lesson = lesson_link(row.lesson) if row.lesson else "none"
        unit = "" if row.route != "software" else " entries"
        out.append(f"| [{row.name}](#{anchor_of(row)}) | {row.section} | {method_count(row, stats)}{unit} | "
                   f"{STATE_WORDS[row.state]} | {lesson} |")
    number = 2
    for route in ("encoded", "informed", "guided", "software"):
        number += 1
        out += ["", f"## {number}. {ROUTE_TITLES[route]}", ""]
        for row in (r for r in rows if r.route == route):
            unit = "entries" if route == "software" else "methods"
            where = f"`{row.family}`" + (f", group `{row.group}`" if row.group else "")
            out += [
                f"### {row.name}",
                "",
                row.simple,
                "",
                "| | |",
                "|---|---|",
                f"| Survey | {row.survey} Source: paper Sec. {row.section}; {upstream_line(row.heading)}. |",
                f"| Catalog | {method_count(row, stats)} {unit} in {where}. |",
                f"| State | {STATE_WORDS[row.state]}. {repo_map.STATES[row.state]} |",
            ]
            if row.anchors:
                out.append(f"| Code | {', '.join(code_link(a) for a in row.anchors)} |")
            if row.here:
                out.append(f"| What it does | {filled(row.here, row.numbers)} |")
            if row.numbers:
                out.append(f"| Measured | {number_sources(row.numbers)} |")
            out.append(f"| Gap | {row.gap} |")
            out += ["", "Read:", ""]
            out += [f"- {reference_line(key)}" for key in row.references]
            out.append("")
        out.pop()
    number += 1
    out += [
        "",
        f"## {number}. The Open Problems of the Survey",
        "",
        "The survey names 6 challenges (paper Sec. 7) and 7 research directions (paper Sec. 8).",
        "This table shows what this repository measured for them.",
        "",
        "| Open problem | What a lesson measured | Lesson | Source of the numbers |",
        "|---|---|---|---|",
    ]
    for title, text, numbers, lesson in repo_map.PROBLEMS:
        out.append(f"| {title} | {filled(text, numbers)} | {lesson_link(lesson)} | {number_sources(numbers)} |")
    out += ["", "| Open problem with no measurement here | Reason |", "|---|---|"]
    out += [f"| {title} | {reason} |" for title, reason in repo_map.NOT_MEASURED]
    number += 1
    out += [
        "",
        f"## {number}. Limits of the Map",
        "",
        "- The state \"Near\" is our reading. The lesson has a related part, but the survey would not list it.",
        "- The survey leaves out one group on purpose (paper Sec. 1.1).",
        "  The group is reinforcement learning with physics only in the state design, the exploration or the simulator.",
        "  So the lessons in `reinforcement_learning/` have no row here.",
        "- The references are our selection from the catalog. The catalog gives labels and no quality score.",
        "",
    ]
    return "\n".join(out)


def anchor_of(row):
    return re.sub(r"[^a-z0-9 -]", "", row.name.lower()).replace(" ", "-")


# ----------------------------------------------------------------------------- READING_LIST.md

def render_reading_list():
    data = extract()
    stats = json.loads(STATS.read_text())
    out = [
        "# Reading List: Physics Priors in Robot Learning",
        "",
        "<!-- Generated by fundamentals/physics_priors/report.py. Do not edit this file by hand. -->",
        "",
        f"The {len(data['references'])} references of [`MAP.md`](MAP.md), sorted by class and by year.",
        f"Each row is a copy of a row of the catalog [TUM-AVS/survey-physics-embedded-robot-learning]({UPSTREAM}/tree/{data['commit'][:7]}) (Apache-2.0).",
        f"The catalog has {stats['references']} references. We selected 2 to 4 for each class.",
        "The selection is ours. The titles, years, venues, links and labels are from the catalog.",
        "",
        "Make another list from the catalog with the reader of this lesson:",
        "",
        "```bash",
        "# Run from the repository root. The command prints a markdown table of 14 rows.",
        "pixi run --frozen -e pora python -m fundamentals.physics_priors.catalog filter --route informed --robot aerial --format md",
        "```",
    ]
    for route in ("encoded", "informed", "guided", "software"):
        out += ["", f"## {ROUTE_TITLES[route]}", ""]
        out += ["| Class | Year | Reference | Venue | Routes | Robots |", "|---|---|---|---|---|---|"]
        for row in (r for r in repo_map.ROWS if r.route == route):
            for key in sorted(row.references, key=lambda k: data["references"][k]["year"]):
                ref = data["references"][key]
                out.append(f"| {row.name} | {ref['year']} | {title_of(ref)} | {ref['venue']} | {ref['routes'] or 'none'} | "
                           f"{ref['robots'] or 'none'} |")
    out.append("")
    return "\n".join(out)


def write_reading_list(entries=None, out=None):
    path = Path(out) if out else HERE / "READING_LIST.md"
    path.write_text(render_reading_list())
    return path


# ----------------------------------------------------------------------------- tables of README.md

def g(value, digits=3):
    return f"{value:.{digits}g}"


def large(value, digits=3):
    """A number with 3 significant digits and no exponent: 17740 gives 17,700."""
    rounded = float(f"{value:.{digits}g}")
    return f"{rounded:,.0f}" if abs(rounded) >= 1000 else g(value, digits)


def span(cell, digits=3):
    return f"{g(cell['mean'], digits)} ({g(cell['min'], digits)} to {g(cell['max'], digits)})"


def readme_blocks():
    stats = json.loads(STATS.read_text())
    r = json.loads(OURS.read_text())
    blocks = {}

    kinds = stats["by_kind"]
    pr, pm = stats["primary_route"], stats["primary_route_manuscript"]
    pp, pmp = stats["primary_route_percent"], stats["primary_route_manuscript_percent"]
    blocks["catalog"] = "\n".join([
        "| Count | Value |",
        "|---|---|",
        f"| References | {stats['references']}: {kinds['method']} methods, {kinds['background']} background, "
        f"{kinds['software']} software, {kinds['survey']} surveys |",
        f"| Methods by route, each counted once | encoded {pr['encoded']} ({pp['encoded']} %), "
        f"informed {pr['informed']} ({pp['informed']} %), guided {pr['guided']} ({pp['guided']} %) |",
        f"| The same for the {stats['methods_in_manuscript']} methods of the manuscript | encoded {pm['encoded']} ({pmp['encoded']} %), "
        f"informed {pm['informed']} ({pmp['informed']} %), guided {pm['guided']} ({pmp['guided']} %) |",
        f"| Methods with two routes | {stats['two_routes']['methods']} ({stats['two_routes']['percent']} %); with three routes: {stats['three_routes']} |",
        f"| Methods on arms or road vehicles | {stats['manipulators_or_vehicles']['methods']} ({stats['manipulators_or_vehicles']['percent']} %) |",
        f"| Methods on legged robots | {stats['robot_labels']['legged-robots']} ({stats['legged_percent']} %) |",
        f"| Methods from 2023 to 2025 | {stats['years']['methods_2023_to_2025']} of {stats['methods']} |",
        f"| Entries with a code link | {stats['code_links']['entries']}, all of the kind software; methods with a code link: {stats['code_links']['methods']} |",
    ])

    e1 = r["e1_three_doors"]
    alone = e1["prior_alone"]
    lines = ["| Learner | Where the prior is | Error inside the data range | Error outside | Swing from 2.5 rad | Change when the prior changes |",
             "|---|---|---|---|---|---|",
             f"| Prior alone, no learning | all of it | {g(alone['rmse_inside'])} | {g(alone['rmse_outside'])} | "
             f"{g(alone['rollout_rmse_rad'])} | does not apply |"]
    where = {"black_box": "nowhere", "guided": "input", "encoded": "architecture", "informed": "loss"}
    for kind in ("black_box", "guided", "encoded", "informed"):
        row = e1["learners"][kind]
        lines.append(f"| {LEARNER_NAMES[kind]} | {where[kind]} | {span(row['rmse_inside'])} | {span(row['rmse_outside'])} | "
                     f"{span(row['rollout_rmse_rad'])} | {g(row['prior_swap_change']['mean'])} |")
    blocks["e1"] = "\n".join(lines)

    lines = ["| Prior | Prior alone | Guided | Encoded | Informed |", "|---|---|---|---|---|"]
    for row in r["e2_prior_quality"]["rows"]:
        cells = [g(row["learners"][k]["rmse_outside"]["mean"]) for k in ("guided", "encoded", "informed")]
        lines.append(f"| {row['prior'].capitalize()} | {g(row['prior_alone']['rmse_outside'])} | " + " | ".join(cells) + " |")
    lines.append(f"| No prior: the black box | does not apply | {g(r['e2_prior_quality']['black_box']['rmse_outside']['mean'])} | | |")
    blocks["e2"] = "\n".join(lines)

    lines = ["| Samples | Black box | Guided | Encoded | Informed |", "|---|---|---|---|---|"]
    for row in r["e3_data_size"]["rows"]:
        cells = [f"{g(row['learners'][k]['rmse_inside']['mean'])} / {g(row['learners'][k]['rmse_outside']['mean'])}"
                 for k in ("black_box", "guided", "encoded", "informed")]
        lines.append(f"| {row['samples']} | " + " | ".join(cells) + " |")
    blocks["e3"] = "\n".join(lines)

    lines = ["| Weight of the physics term | Error inside the data range | Error outside |", "|---|---|---|"]
    for row in r["e4_loss_weight"]["rows"]:
        lines.append(f"| {row['weight']:g} | {span(row['rmse_inside'])} | {span(row['rmse_outside'])} |")
    blocks["e4"] = "\n".join(lines)

    e5 = r["e5_lagrangian"]
    real = e5["real_system"]
    lines = ["| Learner | Weights | Error inside the data range | Error outside | Energy range of a free swing (J), smallest to largest seed | Smallest eigenvalue of the mass matrix |",
             "|---|---|---|---|---|---|",
             f"| Real system | does not apply | 0 | 0 | {g(real['energy_range_j'], 2)} | {g(real['smallest_eigenvalue'])} |"]
    for kind, name in (("black_box", "Plain network"), ("lagrangian", "Lagrangian network")):
        row = e5["learners"][kind]
        eig = span(row["smallest_eigenvalue"]) if "smallest_eigenvalue" in row else "no mass matrix"
        energy = f"{g(row['energy_range_j']['min'])} to {large(row['energy_range_j']['max'])}"
        lines.append(f"| {name} | {row['weights']:,} | {span(row['rmse_inside'])} | {span(row['rmse_outside'])} | "
                     f"{energy} | {eig} |")
    blocks["e5"] = "\n".join(lines)

    lag = e5["learners"]["lagrangian"]
    blocks["e5_terms"] = "\n".join([
        "| Learned quantity | Error against the real system |",
        "|---|---|",
        f"| The three entries of the mass matrix, on 181 pole angles | {span(lag['mass_rmse'])} kg, kg m or kg m² |",
        f"| The potential energy, on the same angles | {span(lag['potential_rmse_j'])} J |",
    ])

    lines = ["| Samples | Plain network: inside / outside | Lagrangian network: inside / outside |", "|---|---|---|"]
    rows = list(r["e6_lagrangian_data"]["rows"])
    rows.append({"samples": r["config"]["cart_pole"]["samples"], "learners": e5["learners"]})
    for row in sorted(rows, key=lambda item: item["samples"]):
        cells = [f"{g(row['learners'][k]['rmse_inside']['mean'])} / {g(row['learners'][k]['rmse_outside']['mean'])}"
                 for k in ("black_box", "lagrangian")]
        lines.append(f"| {row['samples']:,} | " + " | ".join(cells) + " |")
    blocks["e6"] = "\n".join(lines)

    e7 = r["e7_force_loss"]
    lines = ["| Loss of the Lagrangian network | Error inside the data range | Smallest eigenvalue of the mass matrix | Error of the potential (J) |",
             "|---|---|---|---|",
             f"| Acceleration error (the default) | {span(lag['rmse_inside'])} | {span(lag['smallest_eigenvalue'])} | {span(lag['potential_rmse_j'])} |",
             f"| Force error | {span(e7['rmse_inside'])} | {span(e7['smallest_eigenvalue'])} | {span(e7['potential_rmse_j'])} |"]
    blocks["e7"] = "\n".join(lines)

    stats_rows = repo_map.ROWS
    lines = ["| Class of the survey | Methods | State here | Lesson |", "|---|---|---|---|"]
    for row in stats_rows:
        lesson = lesson_link(row.lesson) if row.lesson else "none"
        lines.append(f"| {row.name} | {method_count(row, stats)} | {STATE_WORDS[row.state]} | {lesson} |")
    blocks["map"] = "\n".join(lines)
    return blocks


BLOCK = re.compile(r"(<!-- BEGIN (\w+) -->\n).*?(<!-- END \2 -->)", re.S)


def apply_blocks(text, blocks):
    def swap(match):
        name = match.group(2)
        if name not in blocks:
            raise KeyError(f"README.md has a block {name!r} that report.py does not make")
        return match.group(1) + blocks[name] + "\n" + match.group(3)

    return BLOCK.sub(swap, text)


def documents():
    """{path: text that the file must hold}."""
    readme = HERE / "README.md"
    out = {HERE / "MAP.md": render_map(), HERE / "READING_LIST.md": render_reading_list()}
    if readme.exists():
        out[readme] = apply_blocks(readme.read_text(), readme_blocks())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args(argv)
    if args.extract:
        EXTRACT.write_text(json.dumps(make_extract(), indent=1, ensure_ascii=False) + "\n")
        print(f"saved {EXTRACT}")
    stale = []
    for path, text in documents().items():
        current = path.read_text() if path.exists() else None
        if current != text:
            stale.append(path.name)
            if args.write:
                path.write_text(text)
                print(f"wrote {path}")
    if args.check and stale:
        print("stale: " + ", ".join(stale))
        return 1
    if not stale:
        print("each generated document is current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
