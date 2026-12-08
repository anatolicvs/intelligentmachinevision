"""Reader for the catalog of the survey "Embedding Physics Priors in Robot Learning".

The catalog is the submodule third_party/survey-physics-embedded-robot-learning
(TUM-AVS, Apache-2.0). This module reads two things of it and copies nothing:

  exports/papers.csv   one row for each reference, 11 columns
  bib/**/*.bib         the labels `survey_group` and `survey_added`, which the CSV does not hold

Each number in the lesson and in the digest comes from `counts()`.

Run from the repository root:

    python -m fundamentals.physics_priors.catalog counts
    python -m fundamentals.physics_priors.catalog filter --route informed --robot aerial
    python -m fundamentals.physics_priors.catalog filter --family lagrangian --application control --format md
    python -m fundamentals.physics_priors.catalog reading-list
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SURVEY = REPO / "third_party" / "survey-physics-embedded-robot-learning"
PAPER = "arXiv:2609.22319"

ROUTES = ("guided", "encoded", "informed")
ROUTE_NAMES = {"guided": "Physics-guided", "encoded": "Physics-encoded", "informed": "Physics-informed"}
# One route for each method, for counts that must sum to the total.
# Order of upstream scripts/taxonomy.py, function primary_route: encoded, then informed, then guided.
PRIMARY_ORDER = ("encoded", "informed", "guided")
KINDS = ("method", "software", "survey", "background")


@dataclass(frozen=True)
class Entry:
    """One reference of the catalog."""

    key: str
    title: str
    year: int  # 0 when the catalog gives no year
    venue: str
    kind: str  # method, software, survey or background
    family: str  # path of the BibTeX file below bib/, without the ending
    routes: tuple  # subset of ROUTES; empty for an entry that is not a method
    applications: tuple
    robots: tuple
    link: str
    code: str
    group: str  # sub-section of a family, or ""
    added: str  # date of an entry that came after the manuscript, or ""

    @property
    def primary_route(self):
        for route in PRIMARY_ORDER:
            if route in self.routes:
                return route
        return None

    @property
    def family_route(self):
        """The route of the folder that holds the entry: bib/physics-<route>/."""
        head = self.family.split("/")[0]
        return head[len("physics-"):] if head.startswith("physics-") else None

    @property
    def family_name(self):
        return self.family.split("/")[-1]


def available(root=SURVEY):
    return (Path(root) / "exports" / "papers.csv").exists()


def split(cell):
    return tuple(part.strip() for part in cell.split(";") if part.strip())


ENTRY_START = re.compile(r"^@(\w+)\s*\{\s*([^,\s]+)\s*,", re.M)
LABEL = re.compile(r"survey_(\w+)\s*=\s*\{([^}]*)\}")


def bib_labels(root=SURVEY):
    """{key: {label: value}} for each BibTeX entry. The labels are the `survey_*` fields."""
    labels = {}
    for path in sorted((Path(root) / "bib").rglob("*.bib")):
        text = path.read_text(encoding="utf-8")
        starts = [m for m in ENTRY_START.finditer(text) if m.group(1).lower() not in ("comment", "string", "preamble")]
        for i, match in enumerate(starts):
            end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
            found = {name: value.strip() for name, value in LABEL.findall(text[match.end():end])}
            found["file"] = path.relative_to(Path(root) / "bib").as_posix()[: -len(".bib")]
            labels[match.group(2)] = found
    return labels


def load(root=SURVEY):
    """All entries of the catalog, in the order of the CSV file."""
    root = Path(root)
    if not available(root):
        raise FileNotFoundError(
            "the catalog is missing: run `git submodule update --init third_party/survey-physics-embedded-robot-learning`"
        )
    labels = bib_labels(root)
    entries = []
    with open(root / "exports" / "papers.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            extra = labels.get(row["key"], {})
            entries.append(
                Entry(
                    key=row["key"],
                    title=row["title"],
                    year=int(row["year"]) if row["year"].strip().isdigit() else 0,
                    venue=row["venue"],
                    kind=row["kind"],
                    family=row["family"],
                    routes=tuple(r[len("physics-"):] for r in split(row["routes"])),
                    applications=split(row["applications"]),
                    robots=split(row["robots"]),
                    link=row["link"],
                    code=row["code"],
                    group=extra.get("group", ""),
                    added=extra.get("added", ""),
                )
            )
    return entries


def methods(entries):
    return [e for e in entries if e.kind == "method"]


def select(entries, kind="method", route=None, primary=None, family=None, group=None, application=None,
           robot=None, year_from=None, year_to=None, text=None):
    """The entries that pass each given test. Text tests ignore the case and match a part of the value.

    route    the entry has this route (an entry can have two)
    primary  the primary route of the entry is this route
    family   part of the family path, for example "lagrangian" or "physics-informed/"
    """
    def has(needle, values):
        return any(needle.lower() in value.lower() for value in values)

    out = []
    for e in entries:
        if kind and e.kind != kind:
            continue
        if route and route not in e.routes:
            continue
        if primary and e.primary_route != primary:
            continue
        if family and family.lower() not in e.family.lower():
            continue
        if group and group.lower() != e.group.lower():
            continue
        if application and not has(application, e.applications):
            continue
        if robot and not has(robot, e.robots):
            continue
        if year_from and e.year < year_from:
            continue
        if year_to and e.year > year_to:
            continue
        if text and text.lower() not in e.title.lower():
            continue
        out.append(e)
    return out


def share(part, whole):
    """Percent with one decimal place."""
    return round(100.0 * part / whole, 1) if whole else 0.0


def matrix(entries, field):
    """{value: {route: count}}: a method counts once in each of its routes, as in the upstream tables."""
    cells = {}
    for e in entries:
        for value in getattr(e, field):
            row = cells.setdefault(value, {r: 0 for r in ROUTES})
            for route in e.routes:
                row[route] += 1
    return dict(sorted(cells.items(), key=lambda item: -sum(item[1].values())))


def manuscript_checks(manuscript):
    """The numbers that the paper states, counted on the methods of the manuscript (no `survey_added` label)."""
    n = len(manuscript)
    recent = sum(1 for e in manuscript if 2023 <= e.year <= 2025)
    arm_or_car = sum(1 for e in manuscript if {"manipulators", "vehicles"} & set(e.robots))
    legged = sum(1 for e in manuscript if "legged-robots" in e.robots)
    aerial = [e for e in manuscript if "aerial-robots" in e.robots]
    aerial_informed = sum(1 for e in aerial if "informed" in e.routes)
    return {
        "methods": n,
        "from_2023_to_2025": {"methods": recent, "percent": share(recent, n)},
        "manipulators_or_vehicles": {"methods": arm_or_car, "percent": share(arm_or_car, n)},
        "legged": {"methods": legged, "percent": share(legged, n)},
        "aerial": {"methods": len(aerial), "informed": aerial_informed, "percent": share(aerial_informed, len(aerial))},
        "only_canonical_systems": sum(1 for e in manuscript if e.robots == ("canonical-mechanical-systems",)),
    }


def counts(entries):
    """Each statistic that the lesson and the digest quote."""
    meth = methods(entries)
    n = len(meth)
    primary = Counter(e.primary_route for e in meth)
    manuscript = [e for e in meth if not e.added]
    primary_manuscript = Counter(e.primary_route for e in manuscript)
    by_family = {}
    for e in entries:
        row = by_family.setdefault(e.family, {"entries": 0, "methods": 0, "groups": {}, "method_groups": {}})
        row["entries"] += 1
        row["methods"] += e.kind == "method"
        if e.group:
            row["groups"][e.group] = row["groups"].get(e.group, 0) + 1
            if e.kind == "method":
                row["method_groups"][e.group] = row["method_groups"].get(e.group, 0) + 1
    by_year = {}
    for e in meth:
        row = by_year.setdefault(e.year, {r: 0 for r in ROUTES})
        row[e.primary_route] += 1
    two = [e for e in meth if len(e.routes) > 1]
    other_folder = [e for e in meth if e.family_route and e.family_route not in e.routes]
    labels_with = {name: sum(1 for e in meth if name in e.robots) for name in
                   ("manipulators", "vehicles", "legged-robots", "aerial-robots", "canonical-mechanical-systems")}
    arm_or_car = sum(1 for e in meth if {"manipulators", "vehicles"} & set(e.robots))
    only_canonical = sum(1 for e in meth if e.robots == ("canonical-mechanical-systems",))
    aerial = [e for e in meth if "aerial-robots" in e.robots]
    two_manuscript = sum(1 for e in manuscript if len(e.routes) > 1)
    years = sorted(y for y in by_year if y)
    return {
        "references": len(entries),
        "by_kind": {k: sum(1 for e in entries if e.kind == k) for k in KINDS},
        "methods": n,
        "added_after_manuscript": {"entries": sum(1 for e in entries if e.added),
                                   "methods": n - len(manuscript),
                                   "dates": sorted({e.added for e in entries if e.added})},
        "primary_route": {r: primary[r] for r in ROUTES},
        "primary_route_percent": {r: share(primary[r], n) for r in ROUTES},
        "primary_route_manuscript": {r: primary_manuscript[r] for r in ROUTES},
        "primary_route_manuscript_percent": {r: share(primary_manuscript[r], len(manuscript)) for r in ROUTES},
        "methods_in_manuscript": len(manuscript),
        "any_route": {r: sum(1 for e in meth if r in e.routes) for r in ROUTES},
        "two_routes": {"methods": len(two), "percent": share(len(two), n),
                       "pairs": dict(Counter("+".join(sorted(e.routes, key=ROUTES.index)) for e in two))},
        "two_routes_manuscript": {"methods": two_manuscript, "percent": share(two_manuscript, len(manuscript))},
        "three_routes": sum(1 for e in meth if len(e.routes) == 3),
        "route_not_in_folder": {"methods": len(other_folder), "keys": sorted(e.key for e in other_folder)},
        "by_family": dict(sorted(by_family.items())),
        "by_year_primary_route": {str(y): by_year[y] for y in sorted(by_year)},
        "years": {"first": years[0], "last": years[-1],
                  "methods_2023_to_2025": sum(sum(by_year[y].values()) for y in (2023, 2024, 2025) if y in by_year),
                  "methods_from_2022": sum(sum(by_year[y].values()) for y in by_year if y >= 2022)},
        "applications_by_route": matrix(meth, "applications"),
        "robots_by_route": matrix(meth, "robots"),
        "robot_labels": labels_with,
        "manipulators_or_vehicles": {"methods": arm_or_car, "percent": share(arm_or_car, n)},
        "legged_percent": share(labels_with["legged-robots"], n),
        "only_canonical_systems": only_canonical,
        "aerial_informed_percent": share(sum(1 for e in aerial if "informed" in e.routes), len(aerial)),
        "no_robot_label": sum(1 for e in meth if not e.robots),
        "manuscript_checks": manuscript_checks(manuscript),
        "code_links": {"entries": sum(1 for e in entries if e.code),
                       "methods": sum(1 for e in meth if e.code),
                       "software": sum(1 for e in entries if e.code and e.kind == "software")},
        "software": sum(1 for e in entries if e.kind == "software"),
    }


def as_row(entry):
    return {"key": entry.key, "year": entry.year, "title": entry.title, "venue": entry.venue,
            "routes": "; ".join(entry.routes), "family": entry.family, "group": entry.group,
            "applications": "; ".join(entry.applications), "robots": "; ".join(entry.robots), "link": entry.link}


def to_markdown(found, columns=("year", "title", "venue", "routes", "robots")):
    """A markdown table. The title is a link when the catalog gives one."""
    lines = ["| " + " | ".join(c.capitalize() for c in columns) + " |", "|" + "---|" * len(columns)]
    for e in sorted(found, key=lambda e: (e.year, e.key)):
        row = as_row(e)
        if row["link"]:
            row["title"] = f"[{row['title']}]({row['link']})"
        lines.append("| " + " | ".join(str(row[c]).replace("|", "/") for c in columns) + " |")
    return "\n".join(lines)


def by_key(entries):
    return {e.key: e for e in entries}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("counts", help="print the statistics as JSON")
    flt = sub.add_parser("filter", help="list the entries that pass the tests")
    flt.add_argument("--kind", default="method", choices=KINDS + ("",))
    flt.add_argument("--route", choices=ROUTES)
    flt.add_argument("--primary", choices=ROUTES)
    flt.add_argument("--family")
    flt.add_argument("--group")
    flt.add_argument("--application")
    flt.add_argument("--robot")
    flt.add_argument("--year-from", type=int)
    flt.add_argument("--year-to", type=int)
    flt.add_argument("--text")
    flt.add_argument("--format", choices=("text", "md", "json", "csv"), default="text")
    lst = sub.add_parser("reading-list", help="write READING_LIST.md from the keys of repo_map.py")
    lst.add_argument("--out", help="output file; default: READING_LIST.md of the lesson")
    args = parser.parse_args(argv)

    entries = load()
    if args.command == "counts":
        print(json.dumps(counts(entries), indent=2))
        return 0
    if args.command == "reading-list":
        from . import report

        path = report.write_reading_list(entries, args.out)
        print(f"saved {path}")
        return 0
    options = {k: v for k, v in vars(args).items() if k not in ("command", "format") and v}
    options.setdefault("kind", args.kind)
    found = select(entries, **options)
    if args.format == "json":
        print(json.dumps([as_row(e) for e in found], indent=2))
    elif args.format == "md":
        print(to_markdown(found))
    elif args.format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=list(as_row(found[0])) if found else ["key"])
        writer.writeheader()
        writer.writerows(as_row(e) for e in found)
    else:
        for e in sorted(found, key=lambda e: (e.year, e.key)):
            print(f"{e.year}  {e.key:28s} {'+'.join(e.routes):17s} {e.title[:90]}")
        print(f"{len(found)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
