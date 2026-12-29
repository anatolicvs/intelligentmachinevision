# SPDX-License-Identifier: Apache-2.0
"""From a run to results/ and to the tables of README.md.

    python3 agents/training_agent/report.py collect RUN     # copy the numbers of a run into results/searches.json and results/luck.json
    python3 agents/training_agent/report.py collect RUN repaired        # copy the searches into results/repaired.json
    python3 agents/training_agent/report.py collect RUN                 # after exchange.py: copy its numbers into results/exchange.json
    python3 agents/training_agent/report.py                 # write the tables
    python3 agents/training_agent/report.py chart           # draw assets/planners.png (needs matplotlib)
    python3 agents/training_agent/report.py --check         # exit 1 when a table is not current
"""
import itertools
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
NAMES = {"random": "Random", "tpe": "Optuna (TPE)", "agent": "Language model", "repaired": "Language model, repaired"}


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows))


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def score(search: dict) -> float:
    """Percent of the new games that the chosen recipe won, mean of its new trainings."""
    return 100 * sum(f["won"] for f in search["final"]) / sum(f["games"] for f in search["final"])


def by_searcher() -> dict[str, list[dict]]:
    """The searches of the main run. After the repair of the agent, its new searches are a group of their own."""
    searches = load("searches")["searches"]
    groups = {k: [s for s in searches if s["searcher"] == k] for k in ("random", "tpe", "agent")}
    return groups | ({"repaired": load("repaired")["searches"]} if (HERE / "results" / "repaired.json").exists() else {})


def chance(a: list[float], b: list[float]) -> float:
    """Exact permutation test: how often would mixed labels give a difference of the means at least as large as this one?"""
    both, n, seen = a + b, len(a), abs(statistics.mean(a) - statistics.mean(b)) - 1e-9
    splits = [sum(c) for c in itertools.combinations(both, n)]
    return sum(abs(s / n - (sum(both) - s) / len(b)) >= seen for s in splits) / len(splits)


def show(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def luck() -> str:
    d = load("luck")
    return table(["Games for each training", "Trainings", "Mean", "Worst", "Best", "Standard deviation"],
                 [[n, len(d[k]["won_percent"]), f"{d[k]['mean']} %", f"{min(d[k]['won_percent']):.0f} %", f"{max(d[k]['won_percent']):.0f} %",
                   f"{d[k]['spread']} points"] for n, k in ((100, "games_100"), (500, "games_500"))])


def rounds() -> str:
    """Best training after each round, mean of all searches."""
    rows = []
    for kind, searches in by_searcher().items():
        best = [statistics.mean(max(t["won"] for t in s["trials"] if t["round"] <= r) for s in searches) for r in range(4)]
        rows.append([NAMES[kind], len(searches), *(f"{b:.0f}" for b in best)])
    return table(["Who plans", "Searches", "Round 1", "Round 2", "Round 3", "Round 4"], rows)


def final() -> str:
    groups = by_searcher()
    names = NAMES | {"both": "Language model, all 16 searches"}
    groups["both"] = groups["agent"] + groups["repaired"]
    rows, scores = [], {k: [score(s) for s in v] for k, v in groups.items()}
    for kind, x in scores.items():
        against = ["" if kind == other else show(chance(x, scores[other])) for other in ("random", "tpe")]
        promised = statistics.mean(s["trials"][s["chosen"]["number"]]["won"] for s in groups[kind])
        rows.append([names[kind], f"{promised:.0f} %", f"**{statistics.mean(x):.1f} %**", f"{min(x):.1f} to {max(x):.1f} %", *against])
    return table(["Who plans", "In the search, 100 games", "New seeds, new games", "Worst and best search", "p against random", "p against Optuna"], rows)


def cost() -> str:
    rows = []
    for kind, searches in by_searcher().items():
        plan = statistics.mean(sum(r["plan_s"] for r in s["rounds"]) for s in searches)
        rows.append([NAMES[kind], f"{plan:.0f} s", f"{statistics.mean(s['tokens'] for s in searches):,.0f}", sum(len(s["refused"]) for s in searches)])
    return table(["Who plans", "Time to plan, one search", "Tokens written", "Refused recipes, all searches"], rows)


def exchange() -> str:
    """The failed and the good recipe, with one part exchanged at a time."""
    rows, won = load("exchange")["rows"], {}
    for r in rows:
        won[r["start"], r["exchanged"]] = f"{100 * sum(r['won']) / (len(r['won']) * r['games']):.1f} %"
    recipes = {r["start"]: r["recipe"] for r in rows if r["exchanged"] == "nothing"}

    def value(recipe: dict, part: str) -> str:
        size, lr = f"{recipe['width']} x {recipe['depth']}", str(recipe["lr"])
        return {"nothing": "", "learning rate": lr, "network": size, "network and learning rate": f"{size}, {lr}"}.get(part) if part not in recipe else str(recipe[part])

    return table(["Exchanged", "Value in the failed recipe", "Value in the good recipe", "Failed recipe with the good value", "Good recipe with the failed value"],
                 [[part, value(recipes["failed"], part), value(recipes["good"], part), won["failed", part], won["good", part]]
                  for start, part in won if start == "failed"])


def collect(run: pathlib.Path, name: str = "searches") -> None:
    (HERE / "results").mkdir(exist_ok=True)
    gpus = [line.split(", ") for line in (run / "gpus.csv").read_text().splitlines()[1:]]
    machine = {"gpus": len(gpus), "gpu": gpus[0][1], "driver": gpus[0][2]}
    searches = [json.loads(f.read_text()) for f in sorted(run.glob("*-*.json"))]
    results = {name: {"machine": machine, "searches": searches}} if searches else {}
    for experiment in ("luck", "exchange"):
        if (run / f"{experiment}.json").exists():
            results[experiment] = {"machine": machine, **json.loads((run / f"{experiment}.json").read_text())}
    for file, data in results.items():
        (HERE / "results" / f"{file}.json").write_text(json.dumps(data, indent=1) + "\n")


def chart() -> None:
    """Left: the best training so far. Right: each search as a dot, judged with new seeds and new games."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"random": "#257de0", "tpe": "#f47230", "agent": "#00b894", "repaired": "#8a63d2"}
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 13, "text.color": ink, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), dpi=160, layout="constrained")
    names = []
    for i, (kind, searches) in enumerate(by_searcher().items()):
        best = [statistics.mean(max(t["won"] for t in s["trials"] if t["round"] <= n) for s in searches) for n in range(4)]
        left.plot((6, 12, 18, 24), best, color=colors[kind], lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2, solid_capstyle="round")
        left.annotate(NAMES[kind], (24, best[-1]), xytext=(12, 0), textcoords="offset points", va="center")
        scores = sorted(score(s) for s in searches)
        right.scatter([i + 0.09 * ((n % 3) - 1) for n in range(len(scores))], scores, s=80, color=colors[kind], edgecolor="white", linewidth=2, zorder=3)
        right.plot((i - 0.28, i + 0.28), [statistics.mean(scores)] * 2, color=ink, lw=2, zorder=4)
        names.append(NAMES[kind].replace(" ", "\n", 1) + f"\n{statistics.mean(scores):.1f} %")
    left.set(xlabel="trainings of one search", ylabel="won games of 100, best training so far", xticks=(6, 12, 18, 24), xlim=(5, 32), ylim=(0, 100))
    left.set_title("During the search", loc="left", color=ink)
    right.set(xticks=range(len(NAMES)), xticklabels=names, xlim=(-0.5, len(NAMES) - 0.5), ylim=(0, 100), ylabel="won games in percent")
    right.set_title("The chosen recipe, in new games", loc="left", color=ink)
    for ax in (left, right):
        ax.grid(axis="y", color="#e8e8e8", lw=1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(HERE / "assets" / "planners.png")


def main() -> None:
    if sys.argv[1:2] == ["collect"]:
        return collect(pathlib.Path(sys.argv[2]), *sys.argv[3:4])
    if sys.argv[1:2] == ["chart"]:
        return chart()
    readme = HERE / "README.md"
    text = old = readme.read_text()
    for f in (luck, rounds, final, cost, exchange):
        text, n = re.subn(rf"(<!-- table:{f.__name__} -->\n).*?(<!-- end:{f.__name__} -->)", lambda m: m[1] + f() + "\n" + m[2], text, flags=re.S)
        assert n == 1, f"README.md needs one place for the table {f.__name__}"
    if "--check" in sys.argv:
        sys.exit(text != old and "README.md is not current: run report.py")
    readme.write_text(text)


if __name__ == "__main__":
    main()
