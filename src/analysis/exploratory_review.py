"""Exploratory checks, written after Dr. Jafari's review of the paper draft (December 2026). NOT preregistered.

Every number here was decided after all preregistered results were read: it is labelled exploratory in the paper and
the report, and it never replaces a preregistered result. Nothing is trained or scored. The script reads only
committed result files (results/analysis/{othello,maps}/model_table.csv and summary.json, results/fragility_v2/,
results/D4_probing/) and reuses the statistics code of the preregistered analysis (src/analysis/hypotheses.py: ranks,
Kendall's W, residual rank W, partial Spearman, h3_primary, the configuration bootstrap with 2,000 resamples and
seed 0).

What it computes (numbered as in the review)
    2  w_chance           Kendall's W against chance: the expectation under independent rankings (1/m = 0.25 for
                          four diagnostics) and a permutation null (each diagnostic's scores shuffled
                          independently, 2,000 permutations, seed 0), raw and with competence controlled
    3  seed_repeatability intraclass correlation ICC(1) across the three seeds of each configuration, of each
                          diagnostic's competence controlled ranks (ranks with the competence ranks regressed out),
                          with a configuration bootstrap interval; and disagreement against its seed noise floor
    4  championship_d4    Othello: the D4 partial Spearman with relative fragility v2 within each training
                          distribution, given D1 (as in exploratory_othello.py) and given D1 and architecture
    5  no_detour          Othello: the preregistered H3 statistics (hypotheses.h3_primary) on relative fragility
                          v2 recomputed without the four detour variants, whose drops are measured against the
                          undisturbed self play run rather than the test games
    6  probe_limits       Othello: models whose linear probe at the best layer does no better than the occupancy
                          only baseline; navigation: primary and secondary D4 side by side, by architecture

Run (repo root, seconds, no GPU):
    python src/analysis/exploratory_review.py
Writes results/analysis/exploratory_review.json.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("hypotheses", ROOT / "src/analysis/hypotheses.py")
hy = importlib.util.module_from_spec(_spec)
sys.modules["hypotheses"] = hy
_spec.loader.exec_module(hy)

OUT = ROOT / "results" / "analysis" / "exploratory_review.json"
DIAGS = hy.DIAGS
N_PERM = 2000
PERM_SEED = 0
NUM = {"seed", "competence", "D1", "D2", "D3", "D4", "D4_secondary", "rel_frag_v2", "rel_frag", "in_dist_v2", "disagreement"}


def load(domain: str) -> list[dict]:
    """Admitted, fully scored models of one domain from the preregistered analysis output."""
    path = ROOT / "results" / "analysis" / domain / "model_table.csv"
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["admitted"] != "True" or any(r[d] in ("", "None") for d in DIAGS):
                continue
            for k in NUM & set(r):
                r[k] = float(r[k]) if r[k] not in ("", "None") else None
            rows.append(r)
    return rows


def matrix(rows: list[dict]) -> np.ndarray:
    return np.column_stack([hy.column(rows, d) for d in DIAGS])


# 2. Kendall's W against chance --------------------------------------------------------------------------------------

def w_chance(rows: list[dict]) -> dict:
    M, c = matrix(rows), hy.column(rows, "competence")
    obs = {"raw": hy.kendall_w(M), "competence_controlled": hy.residual_rank_w(M, c)}
    rng = np.random.default_rng(PERM_SEED)
    null = {"raw": [], "competence_controlled": []}
    for _ in range(N_PERM):
        P = np.column_stack([rng.permutation(M[:, j]) for j in range(M.shape[1])])
        null["raw"].append(hy.kendall_w(P))
        null["competence_controlled"].append(hy.residual_rank_w(P, c))
    out = {"n_models": len(rows), "m_rankings": M.shape[1], "expected_W_independent": 1 / M.shape[1]}
    for k, v in obs.items():
        nv = np.array(null[k])
        out[k] = {"W": v, "null_mean": float(nv.mean()), "null_95th_percentile": float(np.percentile(nv, 95)),
                  "p_permutation": float((1 + (nv >= v).sum()) / (1 + len(nv)))}
    return out


# 3. Seed repeatability ----------------------------------------------------------------------------------------------

def icc1(values: np.ndarray, groups: list[np.ndarray]) -> float:
    """One way random effects ICC(1) for groups of equal size k (the seeds of one configuration)."""
    k = len(groups[0])
    G = np.array([values[g] for g in groups])
    grand = G.mean()
    msb = k * ((G.mean(1) - grand) ** 2).sum() / (len(G) - 1)
    msw = ((G - G.mean(1, keepdims=True)) ** 2).sum() / (len(G) * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def seed_repeatability(rows: list[dict], domain: str) -> dict:
    groups = [g for g in hy.clusters(rows) if len(g) == 3]
    c = hy.ranks(hy.column(rows, "competence"))
    rng = np.random.default_rng(hy.BOOT_SEED)
    picks = rng.integers(0, len(groups), size=(hy.N_BOOT, len(groups)))
    out = {"n_configurations": len(groups), "seeds_per_configuration": 3, "icc_competence_controlled_ranks": {},
           "icc_raw_ranks": {}}
    for d in DIAGS:
        x = hy.column(rows, d)
        for key, v in (("icc_competence_controlled_ranks", hy.residual(hy.ranks(x), c)), ("icc_raw_ranks", hy.ranks(x))):
            boots = [icc1(v, [groups[j] for j in p]) for p in picks]
            out[key][d] = {"icc": icc1(v, groups), "ci": hy.interval(np.array(boots))}
    s = json.loads((ROOT / "results" / "analysis" / domain / "summary.json").read_text())["H2"]
    out["disagreement"] = {"mean": s["mean_disagreement"], "seed_noise_floor": s["noise_floor_disagreement_sd"],
                           "ratio": s["mean_disagreement"] / s["noise_floor_disagreement_sd"],
                           "factors_holm_p": {f["factor"]: f["p_holm"] for f in s["factors"]}}
    return out


# 4. D4 within training distributions, Othello ------------------------------------------------------------------------

def _partial_given(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> float:
    ex, ey = hy.residual(hy.ranks(x), controls), hy.residual(hy.ranks(y), controls)
    if ex.std() == 0 or ey.std() == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def championship_d4(rows: list[dict], outcome: str = "rel_frag_v2") -> dict:
    out = {}
    for dist in ("synthetic", "championship", "mixed"):
        rs = [r for r in rows if r["distribution"] == dist]
        x, y, d1 = hy.column(rs, "D4"), hy.column(rs, outcome), hy.column(rs, "D1")
        arch = np.array([r["arch"] for r in rs])
        idx = hy.boot_indices(rs)

        def ctrl(i):
            return np.column_stack([hy.ranks(d1[i]), hy.design([arch[i]])])

        out[dist] = {
            "n_models": len(rs), "n_configurations": len(hy.clusters(rs)),
            "given_D1": {"partial": hy.partial_spearman(x, y, d1),
                         "ci": hy.interval(hy.boot(lambda i: hy.partial_spearman(x[i], y[i], d1[i]), idx))},
            "given_D1_and_architecture": {"partial": _partial_given(x, y, ctrl(np.arange(len(rs)))),
                                          "ci": hy.interval(hy.boot(lambda i: _partial_given(x[i], y[i], ctrl(i)), idx))},
        }
    return out


# 5. Fragility without the detour variants, Othello -------------------------------------------------------------------

def no_detour(rows: list[dict]) -> dict:
    checks = []
    for r in rows:
        f = json.loads((ROOT / "results" / "fragility_v2" / f"{r['model_id']}.json").read_text())
        drops = f["drops"]
        checks.append(abs(np.mean(list(drops.values())) - f["fragility"]))
        kept = [v for k, v in drops.items() if not k.startswith("detour/")]
        r["rel_frag_v2_no_detour"] = float(np.mean(kept)) / float(f["in_distribution_legal_rate"])
        r["n_variants_kept"] = len(kept)
    pre = hy.h3_primary(rows, "rel_frag_v2")
    new = hy.h3_primary(rows, "rel_frag_v2_no_detour")
    keep = lambda h: {"D1_spearman": h["D1_reference"], **{d: {k: h[d][k] for k in ("partial_spearman_given_D1", "ci", "adds_to_D1")}
                                                           for d in ("D2", "D3", "D4")},
                      "strongest": h["strongest"], "strongest_minus_others_ci": h["strongest_minus_others_ci"],
                      "best_predictor": h["best_predictor"]}
    return {"fragility_equals_mean_of_drops_max_abs_error": float(max(checks)),
            "variants_kept": sorted({k for k in json.loads((ROOT / "results" / "fragility_v2" / f"{rows[0]['model_id']}.json").read_text())["drops"] if not k.startswith("detour/")}),
            "preregistered_rel_frag_v2": keep(pre), "without_detours": keep(new),
            "spearman_rel_frag_v2_with_without": hy.spearman(hy.column(rows, "rel_frag_v2"), hy.column(rows, "rel_frag_v2_no_detour"))}


# 6. Probe limitations -------------------------------------------------------------------------------------------------

def probe_limits_othello(rows: list[dict]) -> dict:
    out = {"n_models": len(rows), "not_better_than_occupancy": [], "by_arch": {}, "by_distribution": {}}
    for r in rows:
        d = json.loads((ROOT / "results" / "D4_probing" / f"{r['model_id']}.json").read_text())["details"]
        gain = d["gain_over_occupancy_by_layer"][d["best_layer"]]
        r["gain_over_occupancy_best"] = float(gain)
        if gain <= 0:
            out["not_better_than_occupancy"].append(r["model_id"])
    for key in ("arch", "distribution"):
        for lev in sorted({r[key] for r in rows}):
            rs = [r for r in rows if r[key] == lev]
            out[f"by_{key}"][lev] = {"n": len(rs), "not_better": sum(r["gain_over_occupancy_best"] <= 0 for r in rs),
                                     "mean_gain": float(np.mean([r["gain_over_occupancy_best"] for r in rs]))}
    out["count"] = len(out["not_better_than_occupancy"])
    out["mean_gain_over_occupancy"] = float(np.mean([r["gain_over_occupancy_best"] for r in rows]))
    return out


def probe_limits_maps(rows: list[dict]) -> dict:
    out = {"by_arch": {}}
    for a in ("transformer", "lstm", "mamba"):
        rs = [r for r in rows if r["arch"] == a]
        p, s = hy.column(rs, "D4"), hy.column(rs, "D4_secondary")
        out["by_arch"][a] = {"n": len(rs), "primary_mean": float(p.mean()), "primary_min": float(p.min()),
                             "primary_max": float(p.max()), "n_primary_negative": int((p < 0).sum()),
                             "secondary_mean": float(s.mean()), "secondary_min": float(s.min())}
    s = json.loads((ROOT / "results" / "analysis" / "maps" / "summary.json").read_text())
    h6 = s["H6_sensitivity_secondary_D4"]
    out["H2_primary"] = {f["factor"]: f["p_holm"] for f in s["H2"]["factors"]}
    out["H2_secondary"] = {f["factor"]: f["p_holm"] for f in h6["H2"]["factors"]}
    out["W_primary"] = [s["H1"]["kendall_w"], s["H1"]["kendall_w_residual"]]
    out["W_secondary"] = [h6["H1"]["kendall_w"], h6["H1"]["kendall_w_residual"]]
    out["tau_with_competence_primary"] = s["H1"]["tau_with_competence"]
    return out


def main() -> None:
    oth, nav = load("othello"), load("maps")
    res = {
        "note": "Exploratory checks requested in the instructor's review of the paper draft (2026-12-02); "
                "not preregistered; they never replace a preregistered result.",
        "2_w_chance": {"othello": w_chance(oth), "maps": w_chance(nav)},
        "3_seed_repeatability": {"othello": seed_repeatability(oth, "othello"), "maps": seed_repeatability(nav, "maps")},
        "4_d4_within_distribution_othello": championship_d4(oth),
        "5_no_detour_othello": no_detour(oth),
        "6_probe_limits": {"othello": probe_limits_othello(oth), "maps": probe_limits_maps(nav)},
    }
    OUT.write_text(json.dumps(hy._clean(res), indent=1) + "\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
