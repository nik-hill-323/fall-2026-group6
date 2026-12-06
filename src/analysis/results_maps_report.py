"""Navigation results in words: RESULTS.md and the paper's navigation results section, every number read from the
committed result files by this script (nothing typed by hand).

Reads (all written by the preregistered analysis, src/analysis/hypotheses_maps.py, and the training records):
    results/analysis/maps/summary.json, model_table.csv
    results/zoo_training/maps_*.json                  parameters, final loss, competence per model
Writes:
    results/analysis/maps/RESULTS.md                  plain language summary of every navigation result
    results/analysis/maps/paper_navigation.tex        the paper's navigation results subsection: text and tables,
                                                      ready to \\input or paste into research_paper/Latex/Paper_Temp.tex

Run from the repo root (seconds, no GPU):
    python src/analysis/results_maps_report.py
Run it again after any change to the analysis outputs; both files are rewritten from the result files.
"""

from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "analysis" / "maps"
DIAGS = ["D1", "D2", "D3", "D4"]
ARCHS = ["transformer", "lstm", "mamba"]
ARCH_NAME = {"transformer": "Transformer", "lstm": "LSTM", "mamba": "Mamba"}
SCALES = ["small", "medium", "large"]
DISTS = ["shortest_paths", "noisy_shortest_paths", "random_walks"]
DIST_NAME = {"shortest_paths": "shortest paths", "noisy_shortest_paths": "noisy shortest paths",
             "random_walks": "random walks"}
DIST_SHORT = {"shortest_paths": "shortest", "noisy_shortest_paths": "noisy", "random_walks": "random walks"}
ANCHOR_NAME = {"maps_vafa_shortest_paths": "shortest paths (89M)",
               "maps_vafa_noisy_shortest_paths": "noisy shortest paths (1.5B)",
               "maps_vafa_random_walks": "random walks (1.5B)"}


# ==========================================================================
# Number formatting
# ==========================================================================

def f(x: float | None, d: int = 3) -> str:
    """Plain text number (Markdown)."""
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(c: list | None, d: int = 3) -> str:
    return "n/a" if not c else f"[{f(c[0], d)}, {f(c[1], d)}]"


def t(x: float | None, d: int = 3) -> str:
    """LaTeX number: negative numbers in math mode so the minus sign is a real minus."""
    if x is None:
        return "n/a"
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def tci(c: list | None, d: int = 3) -> str:
    return "n/a" if not c else f"[{t(c[0], d)}, {t(c[1], d)}]"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tp(p: float) -> str:
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


# ==========================================================================
# Data
# ==========================================================================

def load() -> dict:
    s = json.loads((RES / "summary.json").read_text())
    rows = list(csv.DictReader(open(RES / "model_table.csv", newline="")))
    for r in rows:
        for k in ("competence", *DIAGS, "D4_secondary", "rel_frag", "frag", "g9_no_illegal", "g9_reached",
                  "g9_teacher_forced_all_legal", "d3_shortcut_agreement"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "None") else None
        r["admitted"] = r["admitted"] == "True"
    rec = {}
    for p in sorted((ROOT / "results" / "zoo_training").glob("maps_*.json")):
        d = json.loads(p.read_text())
        rec[d["model_id"]] = {"n_params": d["n_params"], "final_loss": d["train"]["final_loss"],
                              "competence": d["eval"]["legal_move_rate"]}
    oth = json.loads((ROOT / "results" / "analysis" / "othello" / "summary.json").read_text())["H1"]
    rev_path = ROOT / "results" / "analysis" / "exploratory_review.json"   # src/analysis/exploratory_review.py
    rev = json.loads(rev_path.read_text()) if rev_path.exists() else None
    return {"s": s, "rows": rows, "rec": rec, "oth": oth, "rev": rev}


CHANCE_W = 0.25   # expected Kendall W for m = 4 independent rankings, 1/m


def perm_p(D: dict, domain: str, key: str) -> str:
    """Exploratory permutation p of W (exploratory_review.json), or n/a before that file exists."""
    rev = D.get("rev")
    return pval(rev["2_w_chance"][domain][key]["p_permutation"]) if rev else "n/a"


def causal_by_arch(rows: list[dict]) -> str:
    """Where the decodable and causal models are, in words (admitted models only)."""
    n = {a: sum(r["admitted"] and r["arch"] == a and r["causal_label"] == "decodable and causal" for r in rows)
         for a in ARCHS}
    parts = [f"{n[a]} {ARCH_NAME[a]}" for a in ARCHS if n[a]]
    if len(parts) == 1:
        return "all of them " + ARCH_NAME[next(a for a in ARCHS if n[a])] + " models"
    return ", ".join(parts)


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def group(rows: list[dict], **kw) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def training_table(D: dict) -> list[dict]:
    out = []
    for a in ARCHS:
        for sc in SCALES:
            ids = [m for m in D["rec"] if m.split("_")[1] == a and m.split("_")[2] == sc]
            row = {"arch": a, "scale": sc, "params": mean([D["rec"][m]["n_params"] for m in ids])}
            for dist in DISTS:
                sub = [m for m in ids if m.split("_", 3)[3].rsplit("_s", 1)[0] == dist]
                row[f"loss_{dist}"] = mean([D["rec"][m]["final_loss"] for m in sub])
                row[f"comp_{dist}"] = mean([D["rec"][m]["competence"] for m in sub])
            out.append(row)
    return out


def descriptives(D: dict) -> tuple[list[dict], list[dict], dict]:
    adm = [r for r in D["rows"] if r["admitted"]]
    keys = ("competence", *DIAGS, "D4_secondary", "rel_frag", "g9_no_illegal")
    def summ(sub):
        o = {k: mean([r[k] for r in sub]) for k in keys}
        o["n"] = len(sub)
        o["causal"] = sum(r["causal_label"] == "decodable and causal" for r in sub)
        return o
    by_as = [{"arch": a, "scale": sc, **summ(group(adm, arch=a, scale=sc))} for a in ARCHS for sc in SCALES]
    by_dist = [{"dist": d, **summ(group(adm, distribution=d))} for d in DISTS]
    return by_as, by_dist, summ(adm)


# ==========================================================================
# RESULTS.md
# ==========================================================================

def results_md(D: dict) -> str:
    s, rows = D["s"], D["rows"]
    c, h1, a3, h2, h3 = s["counts"], s["H1"], s["A3"], s["H2"], s["H3"]
    oth = D["oth"]
    fd = s["fragility_distribution"]["relative_fragility"]
    g10, h6, g9 = s["G10_training_distribution_control"], s["H6_sensitivity_secondary_D4"], s["G9_secondary"]
    cf, d3s = s["H3_causal_flag"], s["D3_shortcut"]
    comp = [r["competence"] for r in rows if r["admitted"]]
    not_adm = s["section5"]["not_admitted"]
    by_as, by_dist, allm = descriptives(D)
    tr = training_table(D)
    pairs = {p["pair"]: p for p in h1["pairs"]}
    h2f = {x["factor"]: x for x in h2["factors"]}
    h6f = {x["factor"]: x for x in h6["H2"]["factors"]}
    L = []
    w = L.append
    w("# WM-Concord: navigation results (81 models)")
    w("")
    w("Written by `src/analysis/results_maps_report.py` from `summary.json`, `model_table.csv` and the training records;")
    w("every number below is read from those files. Preregistered analysis: `src/analysis/hypotheses_maps.py`, run")
    w("on main with every navigation model scored (G12) and tag `prereg-v1.7`. Every interval is a 95% configuration")
    w(f"bootstrap ({s['bootstrap']['n_configurations']} configurations, seeds kept together, "
      f"{s['bootstrap']['resamples']:,} resamples, seed {s['bootstrap']['seed']}; Amendment 4).")
    w("")
    w("## In one paragraph")
    w("")
    w(f"All 81 navigation zoo models were trained and scored with every preregistered result (D1 to D4, the frozen")
    w(f"fragility suite maps-fragility-v1 and the G9 whole route measure), so all three architectures are complete")
    w(f"under G12. {c['admitted']} were admitted; the three seeds of the small LSTM on random walks fall below the 0.50")
    w(f"rule and are reported but left out of H1 to H3. Raw agreement is much weaker than on Othello (Kendall W")
    w(f"{f(h1['kendall_w'])} against {f(oth['kendall_w'])}), and D2 and D4 barely track competence (tau "
      f"{f(h1['tau_with_competence']['D2'])} and {f(h1['tau_with_competence']['D4'])}). With competence controlled W is")
    w(f"{f(h1['kendall_w_residual'])}, modestly above the {CHANCE_W:.2f} expected by chance (exploratory permutation p "
      f"{perm_p(D, 'maps', 'competence_controlled')}),")
    w(f"while Othello's {f(oth['kendall_w_residual'])} is at chance; D1 again tracks competence")
    w(f"(tau {f(h1['tau_with_competence']['D1'])}, so its controlled pairs are not interpretable), and every pair among")
    w(f"D2, D3 and D4 disagrees. The disagreement is systematic by architecture (H2), but the sensitivity analysis with")
    w(f"the secondary D4 number (H6) moves it to training distribution, because the primary D4 score is negative for")
    w(f"transformers. For fragility (H3), D1 itself correlates with relative fragility ({f(h3['D1_reference']['spearman'])}):")
    w(f"the more competent models lose more under the shifts. D2 adds to D1 under the preregistered rule (partial")
    w(f"{f(h3['D2']['partial_spearman_given_D1'])}), D3 and D4 do not, and no single diagnostic wins. The preregistered")
    w(f"training distribution control (G10) removes the D2 link: within each training distribution D2 no longer adds to")
    w(f"D1. On Othello agreement is competence; on navigation the diagnostics agree weakly even on raw scores; on both,")
    w(f"the apparent predictor of fragility runs through the training data.")
    w("")
    w("## Zoo and admission")
    w("")
    w("| | value |")
    w("|---|---|")
    w(f"| Models planned, trained, admitted | {c['planned']}, {c['trained']}, {c['admitted']} |")
    w(f"| Not admitted (validation legal rate below 0.50) | " +
      ", ".join(f"{x['model_id']} ({f(x['competence'], 4)})" for x in not_adm) + " |")
    w(f"| Competence of the admitted models | {f(min(comp))} to {f(max(comp))}, mean {f(st.mean(comp))} |")
    w(f"| Models at competence 0.90 or above (A3) | {a3['n_at_or_above_0.90']} |")
    w(f"| Scored (G12) | transformer {s['G12_completeness']['by_arch']['transformer']['scored']}/27, "
      f"LSTM {s['G12_completeness']['by_arch']['lstm']['scored']}/27, "
      f"Mamba {s['G12_completeness']['by_arch']['mamba']['scored']}/27 |")
    w(f"| Runs not ok (failed, skipped or missing) | {len(s['section5']['runs_not_ok'])} |")
    w("")
    w("Training (mean over 3 seeds; competence is the validation legal rate on 1,000 routes of the model's own distribution):")
    w("")
    w("| Architecture | Scale | Parameters | loss shortest | loss noisy | loss random walks | comp. shortest | comp. noisy | comp. random walks |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in tr:
        w(f"| {ARCH_NAME[r['arch']]} | {r['scale']} | {r['params'] / 1e6:.2f}M | " +
          " | ".join(f(r[f'loss_{d}']) for d in DISTS) + " | " + " | ".join(f(r[f'comp_{d}']) for d in DISTS) + " |")
    w("")
    w("## Descriptives (means over the admitted models)")
    w("")
    w("| Architecture / scale | n | competence | D1 | D2 | D3 | D4 | D4 secondary | relative fragility | G9 no illegal | decodable and causal |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in by_as:
        w(f"| {ARCH_NAME[r['arch']]} {r['scale']} | {r['n']} | {f(r['competence'])} | " +
          " | ".join(f(r[d]) for d in DIAGS) + f" | {f(r['D4_secondary'])} | {f(r['rel_frag'])} | "
          f"{f(r['g9_no_illegal'])} | {r['causal']} of {r['n']} |")
    w("")
    w("| Training data | n | competence | D1 | D2 | D3 | D4 | D4 secondary | relative fragility | G9 no illegal | decodable and causal |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in by_dist:
        w(f"| {DIST_NAME[r['dist']]} | {r['n']} | {f(r['competence'])} | " + " | ".join(f(r[d]) for d in DIAGS) +
          f" | {f(r['D4_secondary'])} | {f(r['rel_frag'])} | {f(r['g9_no_illegal'])} | {r['causal']} of {r['n']} |")
    w("")
    by_arch = {a: descriptives({**D, "rows": [r for r in rows if r["arch"] == a]})[2] for a in ARCHS}
    w(f"* D4 (primary: probe selectivity at the best layer) is negative for transformers (mean "
      f"{f(by_arch['transformer']['D4'])}) and close to 0 for LSTMs ({f(by_arch['lstm']['D4'])}) and Mamba "
      f"({f(by_arch['mamba']['D4'])}): for transformers the control task is easier than the real one, as the pilots")
    w(f"  showed (the control task, token just read and turns so far, is readable from the position embeddings). The")
    w(f"  secondary D4 (Amendment 6 H6: probe accuracy minus the larger of the start and destination baselines) is")
    w(f"  positive for every architecture (transformer {f(by_arch['transformer']['D4_secondary'])}, LSTM "
      f"{f(by_arch['lstm']['D4_secondary'])}, Mamba {f(by_arch['mamba']['D4_secondary'])}).")
    w(f"* D3 is small everywhere (mean {f(allm['D3'])}, at most {f(max(r['D3'] for r in rows if r['admitted'] and r['D3'] is not None))}); across models it rises with its shortcut agreement "
      f"(Spearman {f(d3s['spearman'])} {ci(d3s['ci'])}, mean shortcut agreement {f(d3s['mean_shortcut_agreement'])}).")
    lab = cf["causal_labels"]
    w(f"* D4 causal labels: {lab.get('not decodable', 0)} not decodable, {lab.get('decodable but not causal', 0)} "
      f"decodable but not causal, {lab.get('decodable and causal', 0)} decodable and causal ({causal_by_arch(rows)}).")
    w(f"* Fragility depends mostly on the training data: mean relative fragility "
      + ", ".join(f"{DIST_NAME[r['dist']]} {f(r['rel_frag'])}" for r in by_dist) + ".")
    w(f"* Free play (G9) is hard for every zoo model: mean share of drives with no illegal top token {f(allm['g9_no_illegal'])}.")
    w("")
    w("## H1: concordance")
    w("")
    w(f"{h1['n_models']} admitted models. Tau with competence: " +
      ", ".join(f"{d} {f(h1['tau_with_competence'][d])}" for d in DIAGS) + ". D1 is above 0.90, so its controlled")
    w("pairs are not interpretable (A5).")
    w("")
    w("| Pair | Kendall tau | raw | partial tau given competence | controlled |")
    w("|---|---|---|---|---|")
    for k, p in pairs.items():
        w(f"| {k.replace('-', ' and ')} | {f(p['tau'])} {ci(p['tau_ci'])} | {p['category']} | {f(p['partial_tau'])} {ci(p['partial_tau_ci'])} | {p['partial_category']} |")
    w(f"| Kendall W | {f(h1['kendall_w'])} {ci(h1['kendall_w_ci'])} | | {f(h1['kendall_w_residual'])} {ci(h1['kendall_w_residual_ci'])} | on residual ranks |")
    w("")
    sh = a3["sensitivity_h1"]
    w(f"Sensitivity (A3): on the {a3['n_at_or_above_0.90']} models with competence of at least 0.90, W is "
      f"{f(sh['kendall_w'])} {ci(sh['kendall_w_ci'])} raw and {f(sh['kendall_w_residual'])} on residual ranks; raw "
      f"categories: " + ", ".join(f"{p['pair'].replace('-', ' and ')} {p['category']}" for p in sh["pairs"]) + ".")
    w("")
    w(f"**Answer to H1.** On raw scores the diagnostics agree on navigation much less than on Othello (W "
      f"{f(h1['kendall_w'])} against {f(oth['kendall_w'])}),")
    w(f"and with competence controlled W is {f(h1['kendall_w_residual'])}, modestly above the chance level of "
      f"{CHANCE_W:.2f} (Othello {f(oth['kendall_w_residual'])}, at chance); D1 is again a measure of")
    w("competence, and among D2, D3 and D4 every pair disagrees.")
    w("")
    w("## H2: disagreement")
    w("")
    w(f"Mean disagreement {f(h2['mean_disagreement'])}, seed noise floor {f(h2['noise_floor_disagreement_sd'])}.")
    w("")
    w("| Factor | mean per level | F | p | Holm p | effect | systematic |")
    w("|---|---|---|---|---|---|---|")
    for k in ("arch", "scale", "distribution"):
        x = h2f[k]
        lv = ", ".join(f"{lvl} {f(v)}" for lvl, v in x["level_means"].items())
        w(f"| {k} | {lv} | {x['F']:.2f} | {pval(x['p'])} | {pval(x['p_holm'])} | {f(x['effect'])} | {x['systematic']} |")
    w("")
    w(f"**Answer to H2.** Systematic, by architecture: transformers are ranked least consistently. With the secondary")
    w(f"D4 in place of the primary (H6, sensitivity), architecture is no longer significant (Holm p "
      f"{pval(h6f['arch']['p_holm'])}) and training distribution is (Holm p {pval(h6f['distribution']['p_holm'])}, "
      f"effect {f(h6f['distribution']['effect'])} against a noise floor of {f(h6['H2']['noise_floor_disagreement_sd'])}):")
    w("the architecture effect comes from the primary D4 score of the transformers.")
    w("")
    w("## H3: predictive validity")
    w("")
    w(f"Outcome: relative fragility (maps-fragility-v1), mean {f(fd['mean'])}, standard deviation {f(fd['sd'])}, range "
      f"{f(fd['min'])} to {f(fd['max'])}; {fd['share_within_0.01_of_0'] * 100:.0f}% of the models are within 0.01 of 0.")
    w(f"D1 alone: Spearman {f(h3['D1_reference']['spearman'])} {ci(h3['D1_reference']['ci'])}.")
    w("")
    w("| | partial Spearman given D1 | regression coefficient | adds to D1 |")
    w("|---|---|---|---|")
    for d in ("D2", "D3", "D4"):
        x = h3[d]
        w(f"| {d} | {f(x['partial_spearman_given_D1'])} {ci(x['ci'])} | {f(x['regression_coef'], 2)} {ci(x['regression_ci'], 2)} | {'yes' if x['adds_to_D1'] else 'no'} |")
    w("")
    dd = h3["strongest_minus_others_ci"]
    w(f"Strongest: {h3['strongest']}; differences " + ", ".join(f"{k.replace('-', ' minus ')} {ci(v)}" for k, v in dd.items()) +
      f", so the preregistered verdict is \"{h3['best_predictor']}\". The D4 causal label adds nothing beyond D4")
    w(f"selectivity (partial {f(cf['flag_beyond_D4']['partial_spearman_given_D4'])} {ci(cf['flag_beyond_D4']['partial_ci'])}).")
    w("")
    w("**Training distribution control (G10, preregistered secondary).**")
    w("")
    w("| | (a) coefficient with distribution as a covariate | (b) partial given D1 within " +
      " | within ".join(DIST_NAME[d] for d in DISTS) + " |")
    w("|---|---|" + "---|" * len(DISTS))
    for d in ("D2", "D3", "D4"):
        a = g10["a_regression_with_distribution"][d]
        b = [g10["b_within_distribution"][dist][d] for dist in DISTS]
        w(f"| {d} | {f(a['coef'], 2)} {ci(a['ci'], 2)} | " + " | ".join(f"{f(x['partial_spearman_given_D1'])} {ci(x['ci'])}" for x in b) + " |")
    w("")
    w(f"Configurations per distribution: " + ", ".join(
        f"{DIST_NAME[d]} {g10['b_within_distribution'][d]['n_configurations']}" for d in DISTS) + ".")
    w("")
    w("**Answer to H3.** D2 adds to D1 under the preregistered rule, but the preregistered control shows this is a")
    w("difference between training distributions: random walks models have the highest D2 and almost no fragility,")
    w("and within each distribution D2 no longer adds. No diagnostic predicts fragility among comparable models.")
    w("")
    h6h3 = h6["H3"]
    w("## H6 sensitivity (secondary D4)")
    w("")
    w(f"H1: W {f(h6['H1']['kendall_w'])} {ci(h6['H1']['kendall_w_ci'])}, residual {f(h6['H1']['kendall_w_residual'])}. "
      f"H2: {h6['H2']['verdict']}, by training distribution (above). H3: D4 partial "
      f"{f(h6h3['D4']['partial_spearman_given_D1'])} {ci(h6h3['D4']['ci'])} (adds), D2 "
      f"{f(h6h3['D2']['partial_spearman_given_D1'])} (adds), D3 {f(h6h3['D3']['partial_spearman_given_D1'])}; "
      f"\"{h6h3['best_predictor']}\". The primary D4 decides; this shows how much the negative transformer scores")
    w("shape the primary result.")
    w("")
    w("## G9: whole route measure (preregistered secondary)")
    w("")
    w(f"Spearman of each diagnostic with the share of free play drives with no illegal top token: " +
      ", ".join(f"{d} {f(g9[d]['spearman'])} {ci(g9[d]['ci'])}" for d in DIAGS) + ". Reported, not used in any H decision.")
    w("")
    w("## Anchors (G11, description only)")
    w("")
    w("| Anchor | D1 | D2 | D3 | D4 | D4 secondary | causal | relative fragility | G9 teacher forced all legal | G9 free play no illegal | G9 reached |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in s["anchors"]:
        d3 = f(a["D3"]) if a["D3"] is not None else a["D3_status"]
        w(f"| {ANCHOR_NAME[a['model_id']]} | {f(a['D1'], 4)} | {f(a['D2'])} | {d3} | {f(a['D4'])} | {f(a['D4_secondary'])} | "
          f"{a['causal_label']} | {f(a['rel_frag'])} | {f(a['g9_teacher_forced_all_legal'])} | {f(a['g9_no_illegal'])} | {f(a['g9_reached'])} |")
    w("")
    w("D3 is skipped on the two 1.5B anchors by Amendment 5 G11. The 1.5B anchors were scored with smaller batches")
    w("(memory only, Amendment 6 H5, #193).")
    w("")
    return "\n".join(L)


# ==========================================================================
# The paper's navigation subsection
# ==========================================================================

def paper_tex(D: dict) -> str:
    s, rows = D["s"], D["rows"]
    c, h1, a3, h2, h3 = s["counts"], s["H1"], s["A3"], s["H2"], s["H3"]
    oth = D["oth"]
    fd = s["fragility_distribution"]["relative_fragility"]
    g10, h6, g9, cf = s["G10_training_distribution_control"], s["H6_sensitivity_secondary_D4"], s["G9_secondary"], s["H3_causal_flag"]
    comp = [r["competence"] for r in rows if r["admitted"]]
    by_as, by_dist, allm = descriptives(D)
    by_arch = {a: descriptives({**D, "rows": [r for r in rows if r["arch"] == a]})[2] for a in ARCHS}
    tr = training_table(D)
    pairs = {p["pair"]: p for p in h1["pairs"]}
    h2f = {x["factor"]: x for x in h2["factors"]}
    h6f = {x["factor"]: x for x in h6["H2"]["factors"]}
    lab = cf["causal_labels"]
    rd = {r["dist"]: r for r in by_dist}
    L = []
    w = L.append
    w("% Written by src/analysis/results_maps_report.py from results/analysis/maps/summary.json, model_table.csv and")
    w("% the training records. Every number is read from those files; rerun the script instead of editing numbers.")
    w("")
    w(r"\textbf{Zoo.} All 81 navigation models were trained; " + f"{c['admitted']}" + r" were admitted, and the three")
    w(r"seeds of the small LSTM on random walks fall just below the 0.50 rule (" +
      ", ".join(t(x["competence"]) for x in s["section5"]["not_admitted"]) + r"; scored and reported, left out of H1")
    w(r"to H3). Every model has every preregistered result (D1 to D4, the frozen fragility suite and the whole route")
    w(r"measure), and no run failed, so all three architectures are complete at the cutoff of November 24, 2026")
    w(r"(Amendment 6). Competence of the admitted models ranges from " + t(min(comp)) + " to " + t(max(comp)) +
      " (mean " + t(st.mean(comp)) + r"), well above Othello; it rises with scale for transformers and Mamba but not for LSTMs")
    w(r"(Table~\ref{tab:navtraining}).")
    w("")
    w(r"\begin{table*}[t]")
    w(r"    \centering")
    w(r"    \caption{Navigation training results, mean over 3 seeds. Competence is the legal rate on 1,000 validation")
    w(r"    routes of the model's own distribution.}")
    w(r"    \label{tab:navtraining}")
    w(r"    \footnotesize")
    w(r"    \begin{tabular}{llrrrrrrr}")
    w(r"    \toprule")
    w(r"    & & & \multicolumn{3}{c}{Final training loss} & \multicolumn{3}{c}{Competence (validation legal rate)} \\")
    w(r"    \cmidrule(lr){4-6}\cmidrule(lr){7-9}")
    w(r"    Architecture & Scale & Parameters & shortest & noisy & random & shortest & noisy & random \\")
    w(r"    \midrule")
    for r in tr:
        w(f"    {ARCH_NAME[r['arch']]} & {r['scale']} & {r['params'] / 1e6:.2f}M & " +
          " & ".join(t(r[f'loss_{d}']) for d in DISTS) + " & " + " & ".join(t(r[f'comp_{d}']) for d in DISTS) + r" \\")
    w(r"    \bottomrule")
    w(r"    \end{tabular}")
    w(r"\end{table*}")
    w("")
    w(r"\begin{table*}[t]")
    w(r"    \centering")
    w(r"    \caption{Navigation diagnostic scores, means over the admitted models of each architecture and scale. D4 is")
    w(r"    the primary score (probe selectivity); D4 secondary is the Amendment 6 number (probe accuracy minus the larger")
    w(r"    baseline). Causal: models labelled decodable and causal.}")
    w(r"    \label{tab:navdescriptives}")
    w(r"    \footnotesize")
    w(r"    \setlength{\tabcolsep}{4pt}")
    w(r"    \begin{tabular}{llrrrrrrrrr}")
    w(r"    \toprule")
    w(r"    Architecture & Scale & Competence & D1 & D2 & D3 & D4 & D4 sec. & Rel.\ fragility & Free play & Causal \\")
    w(r"    \midrule")
    for r in by_as:
        w(f"    {ARCH_NAME[r['arch']]} & {r['scale']} & {t(r['competence'])} & " + " & ".join(t(r[d]) for d in DIAGS) +
          f" & {t(r['D4_secondary'])} & {t(r['rel_frag'])} & {t(r['g9_no_illegal'])} & {r['causal']} of {r['n']}" + r" \\")
    w(r"    \bottomrule")
    w(r"    \end{tabular}")
    w(r"\end{table*}")
    w("")
    w(r"\textbf{Inside each diagnostic.} D1 is again almost the same quantity as competence (tau " +
      t(h1["tau_with_competence"]["D1"]) + r"). D3 is small (mean " + t(allm["D3"]) + r", at most")
    w(t(max(r["D3"] for r in rows if r["admitted"] and r["D3"] is not None)) + r") and rises with its shortcut agreement (Spearman " +
      t(s["D3_shortcut"]["spearman"]) + " " + tci(s["D3_shortcut"]["ci"]) + r"). The primary D4 score is negative for")
    w(r"transformers (mean " + t(by_arch["transformer"]["D4"]) + r"), close to 0 for LSTMs (" + t(by_arch["lstm"]["D4"]) +
      ") and small for Mamba (" + t(by_arch["mamba"]["D4"]) + r"): for transformers the control task (the token")
    w(r"just read and the turns so far) is easier to read than the current intersection, as the pilots showed. The")
    w(r"secondary D4 number fixed before scoring (Amendment 6) is positive for every family (" +
      ", ".join(f"{ARCH_NAME[a]} {t(by_arch[a]['D4_secondary'])}" for a in ARCHS) + r"). Of the " + f"{c['admitted']}")
    w(r"models, " + f"{lab.get('not decodable', 0)}" + r" are not decodable, " + f"{lab.get('decodable but not causal', 0)}" +
      r" decodable but not causal and " + f"{lab.get('decodable and causal', 0)}" + r" decodable and causal, " +
      causal_by_arch(rows) + r". Free play is")
    g9a = [a["g9_no_illegal"] for a in s["anchors"] if a["g9_no_illegal"] is not None]
    w(r"hard for every zoo model: on average only " + t(allm["g9_no_illegal"]) + r" of the drives have no illegal top")
    w(r"token, against " + t(min(g9a)) + " to " + t(max(g9a)) + r" for the released anchors.")
    w("")
    w(r"\textbf{Concordance (H1).} The diagnostics agree weakly even on raw scores (Table~\ref{tab:navh1}). W is " +
      t(h1["kendall_w"]) + " " + tci(h1["kendall_w_ci"]) + r" raw and " +
      t(h1["kendall_w_residual"]) + " " + tci(h1["kendall_w_residual_ci"]))
    w(r"on ranks with competence removed, modestly above the " + f"{CHANCE_W:.2f}" + r" expected by chance (exploratory " +
      r"permutation $p$ " + perm_p(D, "maps", "competence_controlled").replace("<", "$<$") + r"); on Othello the same values are " +
      t(oth["kendall_w"]) + " and " + t(oth["kendall_w_residual"]) + r", the second at chance. Tau with competence is " +
      ", ".join(f"{t(h1['tau_with_competence'][d])} for {d}" for d in DIAGS) + r", so the controlled D1")
    w(r"pairs are again not interpretable, and every pair among D2, D3 and D4 disagrees, raw and controlled. On the " +
      f"{a3['n_at_or_above_0.90']}")
    w(r"models with competence of at least 0.90, W is " + t(a3["sensitivity_h1"]["kendall_w"]) + r" raw and " +
      t(a3["sensitivity_h1"]["kendall_w_residual"]) + r" controlled, with the same categories except D1 with D2.")
    w("")
    w(r"\begin{table*}[t]")
    w(r"    \centering")
    w(r"    \caption{Navigation H1 on " + f"{h1['n_models']}" + r" admitted models. Not interpretable: tau(D1, competence) is above 0.90.}")
    w(r"    \label{tab:navh1}")
    w(r"    \footnotesize")
    w(r"    \begin{tabular}{lrlrl}")
    w(r"    \toprule")
    w(r"    Pair & Kendall tau & Raw & Partial tau given competence & Controlled \\")
    w(r"    \midrule")
    for k, p in pairs.items():
        cat = p["partial_category"].replace(" (A5)", "")
        w(f"    {k.replace('-', ', ')} & {t(p['tau'])} {tci(p['tau_ci'])} & {p['category']} & {t(p['partial_tau'])} {tci(p['partial_tau_ci'])} & {cat}" + r" \\")
    w(r"    \midrule")
    w(f"    Kendall W & {t(h1['kendall_w'])} {tci(h1['kendall_w_ci'])} & & {t(h1['kendall_w_residual'])} {tci(h1['kendall_w_residual_ci'])} & on residual ranks" + r" \\")
    w(r"    \bottomrule")
    w(r"    \end{tabular}")
    w(r"\end{table*}")
    w("")
    a, d_ = h2f["arch"], h2f["distribution"]
    w(r"\textbf{Disagreement (H2).} The mean disagreement is " + t(h2["mean_disagreement"]) +
      r" against a seed noise floor of " + t(h2["noise_floor_disagreement_sd"]) + r", and it is")
    w(r"systematic by architecture ($F$ " + f"{a['F']:.2f}" + r", Holm $p$ " + tp(a["p_holm"]) + r", effect " + t(a["effect"]) +
      r"): transformers are ranked least consistently (" + t(a["level_means"]["transformer"]) + r", against " +
      t(a["level_means"]["lstm"]) + " and " + t(a["level_means"]["mamba"]) + r"). Scale (Holm $p$ " +
      tp(h2f["scale"]["p_holm"]) + r") and training")
    w(r"data (Holm $p$ " + tp(d_["p_holm"]) + r") are not. With the secondary D4 number in place of the primary (the")
    w(r"Amendment 6 sensitivity analysis), architecture is no longer significant (Holm $p$ " + tp(h6f["arch"]["p_holm"]) +
      r") and training data is (Holm $p$ " + tp(h6f["distribution"]["p_holm"]) + r", effect " +
      t(h6f["distribution"]["effect"]) + r"),")
    w(r"so the architecture effect comes from the negative primary D4 scores of the transformers")
    w(r"(Table~\ref{tab:navd4}).")
    w("")
    w(r"\begin{table}[t]")
    w(r"    \centering")
    w(r"    \caption{Navigation D4, primary (probe selectivity) and secondary (Amendment 6: probe accuracy minus the larger")
    w(r"    of the start and destination baselines), side by side: mean [range] by architecture, and the H1 and H2 results")
    w(r"    with each. The primary score decides.}")
    w(r"    \label{tab:navd4}")
    w(r"    \footnotesize")
    w(r"    \setlength{\tabcolsep}{2pt}")
    w(r"    \begin{tabular}{lrr}")
    w(r"    \toprule")
    w(r"    & Primary D4 & Secondary D4 \\")
    w(r"    \midrule")
    for a in ARCHS:
        rs = [r for r in rows if r["admitted"] and r["arch"] == a and r["D4"] is not None]
        pr, se = [r["D4"] for r in rs], [r["D4_secondary"] for r in rs]
        w(f"    {ARCH_NAME[a]} ({len(rs)})" + " & " + t(st.mean(pr)) + " [" + t(min(pr)) + ", " + t(max(pr)) + "] & " +
          t(st.mean(se)) + " [" + t(min(se)) + ", " + t(max(se)) + r"] \\")
    w(r"    \midrule")
    w(r"    W, raw & " + t(h1["kendall_w"]) + " & " + t(h6["H1"]["kendall_w"]) + r" \\")
    w(r"    W, controlled & " + t(h1["kendall_w_residual"]) + " & " + t(h6["H1"]["kendall_w_residual"]) + r" \\")
    w(r"    H2 architecture, Holm $p$ & " + tp(h2f["arch"]["p_holm"]) + " & " + tp(h6f["arch"]["p_holm"]) + r" \\")
    w(r"    H2 training data, Holm $p$ & " + tp(h2f["distribution"]["p_holm"]) + " & " + tp(h6f["distribution"]["p_holm"]) + r" \\")
    w(r"    \bottomrule")
    w(r"    \end{tabular}")
    w(r"\end{table}")
    w("")
    w(r"\textbf{Predictive validity (H3).} Relative fragility has mean " + t(fd["mean"]) + r", standard deviation " +
      t(fd["sd"]) + r" and range " + t(fd["min"]) + " to " + t(fd["max"]) + r"; it is")
    w(r"almost entirely a matter of training data (mean " + ", ".join(f"{t(rd[d]['rel_frag'])} for {DIST_NAME[d]}" for d in DISTS) + r").")
    w(r"Unlike on Othello, D1 alone correlates with it (Spearman " + t(h3["D1_reference"]["spearman"]) + " " +
      tci(h3["D1_reference"]["ci"]) + r"): the more competent models lose")
    w(r"more under the shifts. Among D2, D3 and D4, only D2 adds to D1 (Table~\ref{tab:navh3}); D2 is the strongest, but")
    w(r"its difference to D4 has the interval " + tci(h3["strongest_minus_others_ci"]["D2-D4"]) +
      r", so under the preregistered rule no single diagnostic wins. The causal label adds")
    w(r"nothing beyond D4 selectivity (partial " + t(cf["flag_beyond_D4"]["partial_spearman_given_D4"]) + " " +
      tci(cf["flag_beyond_D4"]["partial_ci"]) + r").")
    w("")
    w(r"\begin{table}[t]")
    w(r"    \centering")
    w(r"    \caption{Navigation H3 on " + f"{h3['n_models']}" + r" models, outcome relative fragility (higher breaks more).")
    w(r"    Partial Spearman given D1; (a) coefficient with training data as a covariate; (b) partial given D1 within each")
    w(r"    training distribution (shortest, noisy, random walks). (a) and (b) are the preregistered control (G10).}")
    w(r"    \label{tab:navh3}")
    w(r"    \footnotesize")
    w(r"    \setlength{\tabcolsep}{2.5pt}")
    w(r"    \begin{tabular}{lrrl}")
    w(r"    \toprule")
    w(r"    & Partial given D1 & (a) Coefficient & Adds \\")
    w(r"    \midrule")
    for dg in ("D2", "D3", "D4"):
        x, ga = h3[dg], g10["a_regression_with_distribution"][dg]
        w(f"    {dg} & {t(x['partial_spearman_given_D1'])} {tci(x['ci'])} & {t(ga['coef'], 2)} {tci(ga['ci'], 2)} & "
          f"{'yes' if x['adds_to_D1'] else 'no'}" + r" \\")
    w(r"    \midrule")
    for dg in ("D2", "D3", "D4"):
        b = [g10["b_within_distribution"][dist][dg]["partial_spearman_given_D1"] for dist in DISTS]
        w(f"    (b) {dg} & \\multicolumn{{3}}{{l}}{{" + ", ".join(t(x) for x in b) + r"} \\")
    w(r"    \bottomrule")
    w(r"    \end{tabular}")
    w(r"\end{table}")
    w("")
    gb = g10["b_within_distribution"]
    w(r"\textbf{Training distribution control.} The preregistered control decides how to read the D2 result. With")
    w(r"training data as a covariate, the D2 coefficient falls from " + t(h3["D2"]["regression_coef"], 2) + " " +
      tci(h3["D2"]["regression_ci"], 2) + " to " + t(g10["a_regression_with_distribution"]["D2"]["coef"], 2) + " " +
      tci(g10["a_regression_with_distribution"]["D2"]["ci"], 2) + r", and within each distribution")
    w(r"its partial correlation is close to 0 (" + ", ".join(t(gb[d]["D2"]["partial_spearman_given_D1"]) for d in DISTS) +
      r", every interval including 0). Random walks models have the highest D2 (" + t(rd["random_walks"]["D2"]) + r")")
    w(r"and almost no fragility, so D2 separates the training distributions rather than predicting which comparable")
    w(r"model breaks: the pattern the exploratory analysis found for D4 on Othello, here found by a test written before")
    w(r"any navigation score existed. No diagnostic adds to D1 within any distribution (each with " +
      f"{gb['shortest_paths']['n_configurations']}" + r" or fewer configurations).")
    w("")
    h6h3 = h6["H3"]
    w(r"\textbf{Sensitivity with the secondary D4.} With the secondary D4 number, W rises to " + t(h6["H1"]["kendall_w"]) +
      r" and D4 also adds to D1")
    w(r"(partial " + t(h6h3["D4"]["partial_spearman_given_D1"]) + " " + tci(h6h3["D4"]["ci"]) +
      r"), still with no single winner. The primary score decides, but much of the")
    w(r"navigation disagreement involving D4 comes from how selectivity treats the transformers.")
    w("")
    w(r"\textbf{Whole route measure.} Across models, the share of free play drives with no illegal top token follows D1")
    w(r"(Spearman " + t(g9["D1"]["spearman"]) + " " + tci(g9["D1"]["ci"]) + r") and D3 (" + t(g9["D3"]["spearman"]) +
      " " + tci(g9["D3"]["ci"]) + r"); D2 (" + t(g9["D2"]["spearman"]) + r") and D4 (" + t(g9["D4"]["spearman"]) +
      r") do not reach")
    w(r"significance. This preregistered secondary result is reported and used in no decision.")
    w("")
    w(r"\begin{table}[t]")
    w(r"    \centering")
    w(r"    \caption{Navigation anchors (released models of Vafa et al.), description only. D3 is skipped on the two")
    w(r"    1.5B models by the preregistration.}")
    w(r"    \label{tab:navanchors}")
    w(r"    \footnotesize")
    w(r"    \setlength{\tabcolsep}{3pt}")
    w(r"    \begin{tabular}{lrrr}")
    w(r"    \toprule")
    an = {a["model_id"]: a for a in s["anchors"]}
    order = ["maps_vafa_shortest_paths", "maps_vafa_noisy_shortest_paths", "maps_vafa_random_walks"]
    w(r"    & Shortest & Noisy & Random \\")
    w(r"    & paths, 89M & paths, 1.5B & walks, 1.5B \\")
    w(r"    \midrule")
    def row(name, key, d=3):
        vals = []
        for m in order:
            v = an[m][key]
            vals.append(t(v, d) if isinstance(v, float) else (v if v is not None else "skipped"))
        w(f"    {name} & " + " & ".join(vals) + r" \\")
    row("D1 next token", "D1", 4)
    row("D2 state equiv.", "D2")
    row("D3 inductive bias", "D3")
    row("D4 selectivity", "D4")
    row("D4 secondary", "D4_secondary")
    w(r"    D4 causal & " + " & ".join("causal" if an[m]["causal_label"] == "decodable and causal" else "not causal" for m in order) + r" \\")
    row("Relative fragility", "rel_frag")
    row("Free play, no illegal", "g9_no_illegal")
    w(r"    \bottomrule")
    w(r"    \end{tabular}")
    w(r"\end{table}")
    w("")
    w(r"\textbf{Anchors.} The released models are far stronger than the zoo on every measure, and the random walks model")
    w(r"is also the least fragile (" + t(an["maps_vafa_random_walks"]["rel_frag"]) + r", against " +
      t(an["maps_vafa_shortest_paths"]["rel_frag"]) + r" for shortest paths), the same order by")
    w(r"training data as in the zoo (Table~\ref{tab:navanchors}).")
    w("")
    w(r"\textbf{Answer for navigation.} The diagnostics agree weakly even on raw scores and only modestly above chance")
    w(r"with competence controlled; D1 again measures competence; the remaining")
    w(r"disagreement depends on architecture through the primary D4 score; and the one diagnostic that adds to D1 in")
    w(r"predicting fragility does so only between training distributions, as the preregistered control shows.")
    return "\n".join(L) + "\n"


def main() -> None:
    D = load()
    (RES / "RESULTS.md").write_text(results_md(D) + "\n")
    (RES / "paper_navigation.tex").write_text(paper_tex(D))
    print("wrote", (RES / "RESULTS.md").relative_to(ROOT))
    print("wrote", (RES / "paper_navigation.tex").relative_to(ROOT))


if __name__ == "__main__":
    main()
