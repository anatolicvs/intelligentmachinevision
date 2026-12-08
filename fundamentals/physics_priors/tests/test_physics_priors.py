"""Tests of the lesson on physics priors.

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q fundamentals/physics_priors

Each test checks our code against an independent computation: the validator of the upstream
catalog, the tables of the upstream README, SciPy, a closed-form solution, or the results file.
The catalog tests skip when the submodule third_party/survey-physics-embedded-robot-learning
is not present. The tests of the two examples skip when JAX is not installed.
"""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fundamentals.physics_priors import catalog, report, repo_map

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
STATS = HERE / "results" / "catalog_stats.json"
RESULTS = HERE / "results" / "physics_priors_results.json"
needs_catalog = pytest.mark.skipif(not catalog.available(), reason="needs the submodule of the survey catalog")
needs_jax = pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs JAX")


# ----------------------------------------------------------------------------- the reader of the catalog

@pytest.fixture(scope="module")
def entries():
    return catalog.load()


@pytest.fixture(scope="module")
def stats(entries):
    return catalog.counts(entries)


@needs_catalog
def test_counts_equal_the_upstream_validator(stats):
    """The validator of the catalog prints its own totals. Our reader must give the same."""
    run = subprocess.run([sys.executable, "-B", "scripts/validate.py"], cwd=catalog.SURVEY, capture_output=True, text=True)
    assert "Catalog OK." in run.stdout
    refs, files, methods = map(int, re.search(r"(\d+) references in (\d+) files, (\d+) reviewed methods", run.stdout).groups())
    assert (refs, methods) == (stats["references"], stats["methods"])
    assert files == len(stats["by_family"])
    primary = {route: int(n) for n, route in re.findall(r"(\d+) physics-(\w+) \(", run.stdout)}
    assert primary == stats["primary_route"]


@needs_catalog
def test_counts_equal_the_tables_of_the_upstream_readme(stats):
    readme = (catalog.SURVEY / "README.md").read_text(encoding="utf-8")
    for year, guided, encoded, informed in re.findall(r"^\| (\d{4})\\?\*? \| (\d+) \| (\d+) \| (\d+) \|", readme, re.M):
        assert stats["by_year_primary_route"][year] == {"guided": int(guided), "encoded": int(encoded), "informed": int(informed)}
    names = {"Control": "control", "Estimation": "estimation", "Dynamics Learning": "dynamics-learning",
             "Manipulators": "manipulators", "Aerial robots": "aerial-robots", "Legged robots": "legged-robots"}
    for shown, slug in names.items():
        guided, encoded, informed = map(int, re.search(rf"^\| {shown} \| (\d+) \| (\d+) \| (\d+) \|", readme, re.M).groups())
        table = stats["applications_by_route"] if slug in stats["applications_by_route"] else stats["robots_by_route"]
        assert table[slug] == {"guided": guided, "encoded": encoded, "informed": informed}


@needs_catalog
def test_each_csv_row_has_its_bibtex_labels(entries):
    labels = catalog.bib_labels()
    assert len(labels) == len(entries) == len({e.key for e in entries})
    for e in entries:
        assert labels[e.key]["kind"] == e.kind
        assert labels[e.key]["family"] == labels[e.key]["file"] == e.family


@needs_catalog
def test_each_method_has_one_primary_route(entries, stats):
    methods = catalog.methods(entries)
    assert sum(stats["primary_route"].values()) == len(methods)
    assert all(e.primary_route in e.routes for e in methods)
    two = [e for e in methods if len(e.routes) == 2]
    assert len(two) == stats["two_routes"]["methods"] == sum(stats["two_routes"]["pairs"].values())
    assert sum(stats["any_route"].values()) == len(methods) + len(two)


@needs_catalog
def test_filter_agrees_with_the_count_tables(entries, stats):
    assert len(catalog.select(entries, route="informed", robot="aerial")) == stats["robots_by_route"]["aerial-robots"]["informed"]
    assert len(catalog.select(entries, family="lagrangian")) == stats["by_family"]["physics-encoded/lagrangian-learning-models"]["methods"]
    assert len(catalog.select(entries, group="residual-learning")) == 29
    assert len(catalog.select(entries, kind="software")) == stats["software"]
    assert [e.key for e in catalog.select(entries, text="Deep Lagrangian Networks: Using Physics")] == ["delan_lutter2019"]
    assert catalog.select(entries, primary="guided", year_to=2016)[0].year == 2016
    table = catalog.to_markdown(catalog.select(entries, family="frequency"))
    assert table.count("\n") == 1 + 3 and "](https://" in table


@needs_catalog
def test_the_saved_statistics_and_the_extract_are_current(stats):
    saved = json.loads(STATS.read_text())
    assert {k: v for k, v in saved.items() if k not in ("source", "made_by")} == json.loads(json.dumps(stats)), \
        "the catalog changed: run experiments --only catalog, then report --extract --write"
    assert json.loads(report.EXTRACT.read_text()) == json.loads(json.dumps(report.make_extract()))


def test_the_manuscript_shares_explain_the_numbers_of_the_paper():
    """The paper says 71 % encoded and 4 % with two routes. The entries without `survey_added` give that."""
    saved = json.loads(STATS.read_text())
    assert saved["methods_in_manuscript"] + saved["added_after_manuscript"]["methods"] == saved["methods"]
    assert round(saved["primary_route_manuscript_percent"]["encoded"]) in (71, 72)
    assert round(saved["primary_route_manuscript_percent"]["informed"]) == 13
    assert round(saved["two_routes_manuscript"]["percent"]) == 4
    assert saved["only_canonical_systems"] == 17
    checks = saved["manuscript_checks"]  # each number below is a statement of the paper (Sec. 4, 8 and 9)
    assert checks["from_2023_to_2025"]["percent"] > 50
    assert round(checks["manipulators_or_vehicles"]["percent"]) == 62
    assert checks["legged"]["methods"] == 16 and round(checks["legged"]["percent"]) == 7
    assert round(checks["aerial"]["percent"]) in (43, 44)
    assert checks["only_canonical_systems"] == 17


# ----------------------------------------------------------------------------- the map

def test_each_anchor_of_the_map_is_a_line_of_code():
    for row in repo_map.ROWS:
        for anchor in row.anchors:
            assert report.line_of(anchor) >= 1, (row.id, anchor)
        if row.lesson:
            assert (REPO / row.lesson).is_dir(), row.lesson


def test_each_number_of_the_map_is_in_a_results_file():
    numbers = [n for row in repo_map.ROWS for n in row.numbers] + [n for p in repo_map.PROBLEMS for n in p[2]]
    assert len(numbers) >= 30
    for number in numbers:
        assert isinstance(report.lookup(number), (int, float)), number
    for row in repo_map.ROWS:
        assert row.here.count("{") == len(row.numbers), row.id


def test_the_states_of_the_map_are_consistent():
    for row in repo_map.ROWS:
        assert row.state in repo_map.STATES
        if row.state == "gap":
            assert not row.anchors and not row.numbers and not row.lesson
        else:
            assert row.anchors and row.lesson
        if row.state in ("here", "new"):
            assert row.numbers, f"{row.id}: a class that the repository does needs a measured number"
        assert 2 <= len(row.references) <= 4


def test_the_map_has_one_row_for_each_class_of_the_catalog():
    saved = json.loads(STATS.read_text())
    classes = set()
    for family, row in saved["by_family"].items():
        if family.startswith("physics-"):
            classes |= {(family, group) for group in row["method_groups"]} or {(family, "")}
    classes.add(("software", ""))
    assert {(row.family, row.group) for row in repo_map.ROWS} == classes
    assert sum(report.method_count(row, saved) for row in repo_map.ROWS if row.route != "software") == saved["methods"]


@needs_catalog
def test_each_reference_of_the_map_belongs_to_its_class(entries):
    found = catalog.by_key(entries)
    for row in repo_map.ROWS:
        for key in row.references:
            entry = found[key]
            assert entry.family == row.family and entry.group == row.group, (row.id, key)
            assert entry.kind == ("software" if row.route == "software" else "method"), (row.id, key)


def test_the_generated_documents_are_current():
    for path, text in report.documents().items():
        assert path.read_text() == text, f"{path.name} is stale: run python -m fundamentals.physics_priors.report --write"


# ----------------------------------------------------------------------------- example 1: one prior, three doors

@pytest.fixture(scope="module")
def routes():
    pytest.importorskip("jax")
    from fundamentals.physics_priors import routes

    return routes


@pytest.fixture(scope="module")
def trained(routes):
    """Each of the four learners, seed 0, 1500 steps."""
    out = {}
    for kind in routes.KINDS:
        params, prior, _ = routes.train(kind, 0, steps=1500)
        out[kind] = (params, prior, routes.evaluate(kind, params, prior))
    return out


@needs_jax
def test_the_rollout_equals_scipy(routes):
    from scipy.integrate import solve_ivp

    ours = routes.rollout(routes.true_field, (2.5, 0.0), seconds=5.0)
    ref = solve_ivp(lambda t, s: [s[1], routes.true_acceleration(s[0], s[1])], (0.0, 5.0), (2.5, 0.0),
                    t_eval=np.linspace(0.0, 5.0, 501), rtol=1e-11, atol=1e-12)
    assert np.max(np.abs(ours - ref.y.T)) < 1e-6


@needs_jax
def test_the_prior_of_the_lesson_is_20_percent_too_soft_and_has_no_friction(routes):
    assert np.allclose(routes.make_prior(), [0.8 * routes.K_TRUE, 0.0])
    x = routes.sample_box(np.random.default_rng(0), 50, routes.TEST_BOX)
    exact = routes.make_prior(0.0, routes.DAMPING)
    assert np.allclose(routes.prior_field(exact)(x), routes.true_field(x))


@needs_jax
def test_only_guided_and_encoded_call_the_prior_at_inference(routes):
    """The lifecycle of the survey (Fig. 3), with untrained weights: change the prior after the training."""
    prior = routes.make_prior()
    for kind, uses in (("black_box", False), ("informed", False), ("guided", True), ("encoded", True)):
        change = routes.prior_swap_change(kind, routes.init(kind, 3), prior)
        assert (change > 0.1) == uses, kind


@needs_jax
def test_the_encoded_learner_with_a_zero_network_is_the_prior(routes):
    import jax.numpy as jnp

    params = [(jnp.zeros_like(w), jnp.zeros_like(b)) for w, b in routes.init("encoded", 0)]
    x = routes.sample_box(np.random.default_rng(1), 40, routes.TEST_BOX)
    prior = routes.make_prior()
    assert np.allclose(routes.field("encoded", params, prior)(x), routes.prior_field(prior)(x))


@needs_jax
def test_the_informed_loss_with_weight_0_is_the_data_loss(routes):
    import jax.numpy as jnp

    x, a = routes.make_data(0, 30)
    args = (jnp.asarray(x), jnp.asarray(a), jnp.asarray(routes.collocation()), jnp.asarray(routes.make_prior()))
    params = routes.init("informed", 5)
    plain = float(routes.make_loss("black_box")(params, *args, 0.0))
    assert float(routes.make_loss("informed")(params, *args, 0.0)) == pytest.approx(plain)
    assert float(routes.make_loss("informed")(params, *args, 1.0)) > plain


@needs_jax
def test_the_three_doors_help_in_this_order_outside_the_data(routes, trained):
    outside = {kind: trained[kind][2]["rmse_outside"] for kind in routes.KINDS}
    assert outside["encoded"] < outside["guided"] < outside["black_box"]
    assert outside["encoded"] < 0.5 * outside["informed"]
    assert trained["black_box"][2]["rmse_inside"] < 0.1


@needs_jax
def test_the_informed_learner_copies_the_prior_outside_the_data(routes, trained):
    alone = routes.score(routes.prior_field(routes.make_prior()))
    informed = trained["informed"][2]
    assert informed["rmse_outside"] == pytest.approx(alone["rmse_outside"], rel=0.1)
    assert informed["rmse_inside"] > 3.0 * trained["black_box"][2]["rmse_inside"]


@needs_jax
def test_with_the_exact_prior_the_informed_learner_is_good_outside(routes):
    exact = routes.make_prior(0.0, routes.DAMPING)
    params, prior, _ = routes.train("informed", 0, prior=exact, steps=1500)
    assert routes.evaluate("informed", params, prior)["rmse_outside"] < 0.25


# ----------------------------------------------------------------------------- example 2: the Lagrangian network

@pytest.fixture(scope="module")
def lag():
    pytest.importorskip("jax")
    from fundamentals.physics_priors import lagrangian

    return lagrangian


@pytest.fixture(scope="module")
def trained_cart(lag):
    out = {}
    for kind in ("black_box", "lagrangian"):
        params, _ = lag.train(kind, 0, steps=1500)
        out[kind] = (params, lag.evaluate(kind, params))
    return out


@needs_jax
def test_the_automatic_euler_lagrange_code_equals_the_closed_form(lag):
    import jax
    import jax.numpy as jnp

    q, qd, force = lag.sample(np.random.default_rng(0), 200, lag.TEST_BOX)
    tau = jnp.stack([jnp.asarray(force), jnp.zeros(200)], axis=1)
    auto = jax.vmap(lambda a, b, c: lag.forward_dynamics(lag.true_lagrangian, a, b, c))(jnp.asarray(q), jnp.asarray(qd), tau)
    qdd = lag.closed_form_acceleration(q, qd, force)
    assert np.max(np.abs(np.asarray(auto) - qdd)) < 1e-9
    back = jax.vmap(lambda a, b, c: lag.inverse_dynamics(lag.true_lagrangian, a, b, c))(jnp.asarray(q), jnp.asarray(qd), jnp.asarray(qdd))
    assert np.max(np.abs(np.asarray(back) - np.asarray(tau))) < 1e-9


@needs_jax
def test_the_real_cart_keeps_its_energy(lag):
    assert lag.energy_range(lambda q, qd, force: lag.closed_form_acceleration(q, qd, force)) < 1e-4
    assert lag.energy([0.0, 0.0], [0.0, 0.0])[0] == pytest.approx(-lag.M_POLE * lag.GRAVITY * lag.LENGTH)


@needs_jax
def test_the_learned_mass_matrix_is_positive_definite_for_any_weights(lag):
    import jax

    rng = np.random.default_rng(0)
    for seed in range(5):
        params = lag.lagrangian_init(seed)
        params["mass"] = [(8.0 * w, b + 1.0) for w, b in params["mass"]]  # wild weights
        q = np.column_stack([rng.uniform(-3, 3, 100), rng.uniform(-6, 6, 100)])
        mass = np.asarray(jax.vmap(lambda p: lag.learned_mass(params, p))(jax.numpy.asarray(q)))
        assert np.allclose(mass, np.swapaxes(mass, 1, 2))
        assert np.linalg.eigvalsh(mass).min() >= 0.999 * lag.EPS


@needs_jax
def test_an_untrained_lagrangian_network_keeps_its_own_energy(lag):
    """The property comes from the structure, not from the data: a free rollout of any weights conserves T + V."""
    import jax
    import jax.numpy as jnp

    params = lag.lagrangian_init(7)
    q, qd = lag.rollout(lag.predictor("lagrangian", params), np.array([0.0, 1.0]), np.array([0.3, -0.5]), seconds=3.0)
    own = np.asarray(jax.vmap(lambda a, b: lag.learned_energy(params, a, b))(jnp.asarray(q), jnp.asarray(qd)))
    assert own.max() - own.min() < 1e-6 * max(1.0, abs(own[0]))
    real = lag.energy(q, qd)
    assert real.max() - real.min() > 1e-3  # the untrained network does not know the real energy


@needs_jax
def test_the_lagrangian_network_is_better_outside_the_data(trained_cart):
    plain, structured = trained_cart["black_box"][1], trained_cart["lagrangian"][1]
    assert structured["rmse_outside"] < 0.75 * plain["rmse_outside"]
    assert structured["energy_range_j"] < plain["energy_range_j"]
    assert structured["mass_rmse"] < 0.05
    assert structured["smallest_eigenvalue"] > 0.02


# ----------------------------------------------------------------------------- the results file

@pytest.fixture(scope="module")
def results():
    return json.loads(RESULTS.read_text())


def test_the_results_file_is_from_the_full_run(results):
    assert results["quick"] is False
    assert results["config"]["seeds"] == [0, 1, 2, 3, 4] and results["config"]["steps"] == 3000
    for row in results["e1_three_doors"]["learners"].values():
        assert row["runs"] == 5


def test_the_results_support_the_sentences_of_stage_1(results):
    e1 = results["e1_three_doors"]
    out = {k: v["rmse_outside"] for k, v in e1["learners"].items()}
    assert out["encoded"]["max"] < out["guided"]["min"] and out["guided"]["mean"] < out["black_box"]["mean"]
    assert out["informed"]["mean"] == pytest.approx(e1["prior_alone"]["rmse_outside"], rel=0.05)
    assert e1["learners"]["informed"]["rmse_inside"]["min"] > 5 * e1["learners"]["black_box"]["rmse_inside"]["max"]
    assert e1["learners"]["black_box"]["prior_swap_change"]["max"] == 0 == e1["learners"]["informed"]["prior_swap_change"]["max"]
    assert e1["learners"]["guided"]["prior_swap_change"]["min"] > 0.5
    rows = {row["prior"]: row for row in results["e2_prior_quality"]["rows"]}
    exact = {k: v["rmse_outside"]["mean"] for k, v in rows["exact"]["learners"].items()}
    assert exact["informed"] < exact["encoded"] < exact["guided"]
    for row in rows.values():
        if row["prior"] != "exact":
            assert row["learners"]["informed"]["rmse_outside"]["mean"] == pytest.approx(row["prior_alone"]["rmse_outside"], rel=0.05)
            assert row["learners"]["encoded"]["rmse_outside"]["mean"] < 0.6 * row["prior_alone"]["rmse_outside"]
    sizes = results["e3_data_size"]["rows"]
    assert sizes[-1]["learners"]["black_box"]["rmse_outside"]["mean"] > 0.9 * sizes[0]["learners"]["black_box"]["rmse_outside"]["mean"]
    assert sizes[0]["learners"]["encoded"]["rmse_inside"]["mean"] < sizes[0]["learners"]["black_box"]["rmse_inside"]["mean"]
    inside = [row["rmse_inside"]["mean"] for row in results["e4_loss_weight"]["rows"]]
    assert inside == sorted(inside) and inside[-1] > 5 * inside[0]


def test_the_results_support_the_sentences_of_stage_2(results):
    e5 = results["e5_lagrangian"]
    plain, structured = e5["learners"]["black_box"], e5["learners"]["lagrangian"]
    assert structured["rmse_outside"]["max"] < 0.5 * plain["rmse_outside"]["min"]
    assert structured["energy_range_j"]["max"] < 0.1 * plain["energy_range_j"]["min"]
    assert structured["smallest_eigenvalue"]["min"] == pytest.approx(e5["real_system"]["smallest_eigenvalue"], rel=0.1)
    assert structured["weights"] > plain["weights"]  # the better result does not come from fewer weights
    few = results["e6_lagrangian_data"]["rows"][0]
    assert few["samples"] == 30 and few["learners"]["lagrangian"]["rmse_outside"]["mean"] > 5.0
    force = results["e7_force_loss"]
    assert force["rmse_inside"]["mean"] > 3 * structured["rmse_inside"]["mean"]
    assert force["potential_rmse_j"]["mean"] > 3 * structured["potential_rmse_j"]["mean"]


def test_the_numbers_in_the_text_of_the_readme_are_in_the_results_files(results):
    """The tables of the README are generated. This test guards the numbers in its sentences after a new run."""
    text = (HERE / "README.md").read_text()
    saved = json.loads(STATS.read_text())
    e1, e5 = results["e1_three_doors"], results["e5_lagrangian"]
    priors = {row["prior"]: row for row in results["e2_prior_quality"]["rows"]}
    sizes = {row["samples"]: row for row in results["e3_data_size"]["rows"]}
    plain, structured = e5["learners"]["black_box"], e5["learners"]["lagrangian"]

    def outside(row, kind):
        return report.g(row["learners"][kind]["rmse_outside"]["mean"])

    sentences = [
        f"The black box has an error of {outside(e1, 'black_box')} rad/s²; the encoded learner has {outside(e1, 'encoded')}.",
        f"({outside(e1, 'informed')} against {report.g(e1['prior_alone']['rmse_outside'])} for the prior alone)",
        f"The loss: {outside(priors['exact'], 'informed')} rad/s². The encoded learner has {outside(priors['exact'], 'encoded')}.",
        f"Its error is {outside(sizes[8], 'black_box')} with 8 samples and {outside(sizes[200], 'black_box')} with 200.",
        f"A {plain['rmse_outside']['mean'] / structured['rmse_outside']['mean']:.1f} times smaller error",
        f"the encoded learner has {outside(priors['no friction'], 'encoded')} rad/s², "
        f"and the informed learner has {outside(priors['no friction'], 'informed')}",
        f"A free swing starts with {report.g(e5['real_system']['energy_at_start_j'], 4)} J",
        f"stays within {report.g(structured['energy_range_j']['max'])} J in each seed",
        f"{report.g(structured['energy_range_j']['min'])} to {report.g(structured['energy_range_j']['max'])} J in E5",
        f"it added {saved['added_after_manuscript']['methods']} methods",
        "The {methods} methods of the manuscript give {encoded} %, {guided} % and {informed} %.".format(
            methods=saved["methods_in_manuscript"], **saved["primary_route_manuscript_percent"]),
        f"The {saved['code_links']['entries']} code links all belong to software entries.",
        f"The catalog has {saved['by_family']['physics-encoded/lagrangian-learning-models']['methods']} methods of this family",
        f"a class with {saved['by_family']['physics-encoded/topology-learning']['methods']} methods",
    ]
    for sentence in sentences:
        assert sentence in text, f"README.md has no sentence with: {sentence}"
