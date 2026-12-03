# -*- coding: utf-8 -*-
"""
Reproduce the reported BaLLM-Model results from the deposited artifacts, with paired
statistical comparisons against logistic regression.

Nothing in this script is hard-coded: every number is recomputed from
  data/{antibiotic}_X_test_valid_labeled.csv, data/{antibiotic}_y_test_labeled.csv
      (the held-out 20% Antibiogram test folds; split made with random_state=42)
  results/KG model parameters/{antibiotic}_gene_strength.csv      (covariates and prior scores)
  results/KG model parameters/{antibiotic}_logistic_model.pkl     (fitted logistic regression)
  results/KG model parameters/{antibiotic}_posterior_params_2.5.npz (RWMH posterior draws)

Outputs (written to --out, default results/reproduce):
  table2_metrics_and_tests.csv   per-antibiotic accuracy, sensitivity, specificity, F1, MCC, AUC
                                 for both models (Table 2 and Supplementary Table 2), exact McNemar
                                 test on paired predictions, DeLong test on paired AUCs, and paired
                                 bootstrap 95% CIs for the difference in every metric
  pooled_accuracy.csv            accuracy pooled over antibiotics, for each dataset. Isolates recur
                                 across antibiotics, so the CI and P value for the difference come
                                 from a bootstrap that resamples whole isolates (not McNemar)
  table2_across_antibiotics.csv  Wilcoxon signed-rank test across the 29 antibiotics, per metric
  external_{dataset}.csv         the same comparison on an external dataset (Table 3), when the raw
                                 genotype / phenotype files are supplied with --external-dir

Usage:
  python code/reproduce_results.py
  python code/reproduce_results.py --external-dir /path/to/purified_data

Threshold: an isolate is called resistant when the posterior mean probability exceeds 0.5.
"""
import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLD = 0.5
METRICS = ["acc", "sens", "spec", "f1", "mcc", "auc"]


def auc_score(y, p):
    """Area under the ROC curve via the Mann-Whitney statistic (ties count 0.5)."""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(y, p):
    yh = p > THRESHOLD
    tp = np.sum(yh & (y == 1)); tn = np.sum(~yh & (y == 0))
    fp = np.sum(yh & (y == 0)); fn = np.sum(~yh & (y == 1))
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "acc": (tp + tn) / len(y),
        "sens": tp / (tp + fn) if tp + fn else np.nan,
        "spec": tn / (tn + fp) if tn + fp else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "mcc": (tp * tn - fp * fn) / den if den else 0.0,
        "auc": auc_score(y, p),
    }


def delong_p(y, p1, p2):
    """Two-sided DeLong test for two correlated AUCs on the same samples."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    if m < 2 or n < 2:
        return np.nan

    def components(p):
        psi = (p[pos][:, None] > p[neg][None, :]) + 0.5 * (p[pos][:, None] == p[neg][None, :])
        return psi.mean(), psi.mean(1), psi.mean(0)

    a1, v10a, v01a = components(p1)
    a2, v10b, v01b = components(p2)
    S = np.cov(np.vstack([v10a, v10b])) / m + np.cov(np.vstack([v01a, v01b])) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return 1.0
    return float(2 * stats.norm.sf(abs(a1 - a2) / np.sqrt(var)))


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test. Returns (#only b correct, #only a correct, two-sided p)."""
    b_only = int(np.sum(correct_b & ~correct_a))
    a_only = int(np.sum(correct_a & ~correct_b))
    p = stats.binomtest(b_only, b_only + a_only, 0.5).pvalue if b_only + a_only else 1.0
    return b_only, a_only, p


def predict(abx, X, model_dir):
    with open(os.path.join(model_dir, f"{abx}_logistic_model.pkl"), "rb") as f:
        clf = pickle.load(f)
    p_logit = clf.predict_proba(X)[:, 1]
    post = np.load(os.path.join(model_dir, f"{abx}_posterior_params_2.5.npz"))
    logits = post["posterior_beta0"] + X @ post["posterior_beta"]   # (n_isolates, n_draws)
    p_ballm = (1 / (1 + np.exp(-logits))).mean(axis=1)              # posterior mean probability
    return p_logit, p_ballm


def compare(abx, y, p_logit, p_ballm, n_boot, rng):
    m_l, m_b = metrics(y, p_logit), metrics(y, p_ballm)
    b_only, l_only, p_mc = mcnemar_exact((p_logit > THRESHOLD) == y, (p_ballm > THRESHOLD) == y)
    row = {"antibiotic": abx, "n": len(y), "pct_resistant": 100 * y.mean(),
           "ballm_only_correct": b_only, "logistic_only_correct": l_only,
           "mcnemar_p": p_mc, "delong_p": delong_p(y, p_ballm, p_logit)}
    diffs = {k: [] for k in METRICS}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        a, b = metrics(y[i], p_logit[i]), metrics(y[i], p_ballm[i])
        for k in METRICS:
            diffs[k].append(b[k] - a[k])
    for k in METRICS:
        row[f"{k}_logistic"], row[f"{k}_ballm"] = m_l[k], m_b[k]
        d = np.array(diffs[k], dtype=float)
        d = d[~np.isnan(d)]
        row[f"{k}_diff_ci_low"], row[f"{k}_diff_ci_high"] = (
            np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
    return row


def across_antibiotics(R):
    out = []
    for k in METRICS:
        d = (R[f"{k}_ballm"] - R[f"{k}_logistic"]).dropna()
        nz = d[d.abs() > 1e-12]
        out.append({
            "metric": k, "n_antibiotics": len(d),
            "mean_logistic": R[f"{k}_logistic"].mean(), "mean_ballm": R[f"{k}_ballm"].mean(),
            "mean_diff": d.mean(), "median_diff": d.median(),
            "ballm_better": int((d > 1e-12).sum()), "tied": int((d.abs() <= 1e-12).sum()),
            "ballm_worse": int((d < -1e-12).sum()),
            "wilcoxon_p_two_sided": stats.wilcoxon(nz).pvalue if len(nz) else np.nan,
        })
    return pd.DataFrame(out)


def pooled_accuracy(pool, seed, n_boot=20000):
    """Accuracy over all antibiotics pooled.

    The same isolate is tested against several antibiotics, so pooled predictions are not
    independent and the McNemar test does not apply. The confidence interval and P value for
    the difference in accuracy come from a bootstrap that resamples whole isolates, keeping all
    predictions of a resampled isolate together.
    """
    P = pd.concat(pool)
    cl, cb = P["correct_logistic"].values, P["correct_ballm"].values
    g = pd.DataFrame({"id": P["sample_id"].values, "d": cb.astype(int) - cl.astype(int)}).groupby("id")["d"].agg(["sum", "size"])
    s, n = g["sum"].values, g["size"].values
    rng = np.random.default_rng(seed)          # separate generator: per-antibiotic results are unaffected
    bt = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        i = rng.integers(0, len(s), (min(1000, n_boot - start), len(s)))
        bt[start:start + len(i)] = s[i].sum(1) / n[i].sum(1)
    p = min(1.0, 2 * min((bt <= 0).mean(), (bt >= 0).mean()))
    return {"predictions": len(P), "isolates": len(g),
            "acc_logistic": cl.mean(), "acc_ballm": cb.mean(), "acc_diff": cb.mean() - cl.mean(),
            "acc_diff_ci_low": np.percentile(bt, 2.5), "acc_diff_ci_high": np.percentile(bt, 97.5),
            "bootstrap_p": max(p, 1 / n_boot), "bootstrap_p_is_upper_bound": p < 1 / n_boot,
            "models_disagree": int((cl != cb).sum()),
            "ballm_only_correct": int((cb & ~cl).sum()), "logistic_only_correct": int((cl & ~cb).sum()),
            "isolates_net_better_ballm": int((s > 0).sum()), "isolates_net_better_logistic": int((s < 0).sum())}


def run_antibiogram(model_dir, data_dir, n_boot, rng, seed):
    rows, pool = [], []
    abxs = sorted(f[: -len("_gene_strength.csv")] for f in os.listdir(model_dir) if f.endswith("_gene_strength.csv"))
    for abx in abxs:
        genes = pd.read_csv(os.path.join(model_dir, f"{abx}_gene_strength.csv"))["gene"].tolist()
        X = pd.read_csv(os.path.join(data_dir, f"{abx}_X_test_valid_labeled.csv"))
        y = pd.read_csv(os.path.join(data_dir, f"{abx}_y_test_labeled.csv"))
        assert (X["sample_id"].values == y["sample_id"].values).all(), abx
        Xv, yv = X[genes].values.astype(float), y["phenotype"].values.astype(int)
        p_l, p_b = predict(abx, Xv, model_dir)
        rows.append(compare(abx, yv, p_l, p_b, n_boot, rng))
        pool.append(pd.DataFrame({"sample_id": X["sample_id"].values,
                                  "correct_logistic": (p_l > THRESHOLD) == yv, "correct_ballm": (p_b > THRESHOLD) == yv}))
    return pd.DataFrame(rows), pooled_accuracy(pool, seed + 1)


def run_external(name, geno_file, pheno_file, model_dir, n_boot, rng, seed, bacteria=None):
    g, p = pd.read_csv(geno_file), pd.read_csv(pheno_file)
    p["phenotype"] = p["phenotype"].map({"resistant": 1, "susceptible": 0})
    g["variants"] = g["variants"].str.split(".").str[0]           # KEGG orthology before the dot
    if bacteria:
        p = p[p["bacteria"] == bacteria]
    carried = g.groupby("sample_id")["variants"].agg(set).to_dict()
    rows, pool = [], []
    for abx, d in p.groupby(p["antibiotics"].str.lower()):
        if not os.path.exists(os.path.join(model_dir, f"{abx}_gene_strength.csv")):
            continue
        d = d.drop_duplicates("sample_id")
        genes = pd.read_csv(os.path.join(model_dir, f"{abx}_gene_strength.csv"))["gene"].tolist()
        Xv = np.array([[1.0 if k in carried.get(s, set()) else 0.0 for k in genes] for s in d["sample_id"]])
        yv = d["phenotype"].values.astype(int)
        p_l, p_b = predict(abx, Xv, model_dir)
        rows.append(compare(abx, yv, p_l, p_b, n_boot, rng))
        pool.append(pd.DataFrame({"sample_id": d["sample_id"].values,
                                  "correct_logistic": (p_l > THRESHOLD) == yv, "correct_ballm": (p_b > THRESHOLD) == yv}))
    return pd.DataFrame(rows), pooled_accuracy(pool, seed + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.join(REPO, "results", "KG model parameters"))
    ap.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    ap.add_argument("--external-dir", default=None,
                    help="folder with Shelburne_VAMP.csv / Shelburne_phenotype.csv and "
                         "ARIsolateBank_VAMP.csv / ARIsolateBank_phenotype.csv")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "reproduce"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)

    R, pooled = run_antibiogram(a.model_dir, a.data_dir, a.n_boot, rng, a.seed)
    pooled_rows = [dict(dataset="Antibiogram test folds", **pooled)]
    R.to_csv(os.path.join(a.out, "table2_metrics_and_tests.csv"), index=False)
    W = across_antibiotics(R)
    W.to_csv(os.path.join(a.out, "table2_across_antibiotics.csv"), index=False)
    print("== Antibiogram held-out test folds (Table 2 / Supplementary Table 2) ==")
    print(R[["antibiotic", "n", "acc_logistic", "acc_ballm", "ballm_only_correct", "logistic_only_correct",
             "mcnemar_p", "mcc_logistic", "mcc_ballm", "auc_logistic", "auc_ballm", "delong_p"]].round(3).to_string(index=False))
    print("\nAcross antibiotics (Wilcoxon signed-rank):")
    print(W.round(4).to_string(index=False))
    print("\nPooled over antibiotics (isolate-cluster bootstrap):", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pooled.items()})

    if a.external_dir:
        for name, bact in [("Shelburne", None), ("ARIsolateBank", None), ("ARIsolateBank", "Citrobacter freundii")]:
            gf = os.path.join(a.external_dir, f"{name}_VAMP.csv")
            pf = os.path.join(a.external_dir, f"{name}_phenotype.csv")
            if not (os.path.exists(gf) and os.path.exists(pf)):
                print(f"\n[skip] {name}: files not found in {a.external_dir}")
                continue
            E, pooled = run_external(name, gf, pf, a.model_dir, a.n_boot, rng, a.seed, bact)
            tag = name + ("_" + bact.replace(" ", "_") if bact else "")
            E.to_csv(os.path.join(a.out, f"external_{tag}.csv"), index=False)
            print(f"\n== External: {tag} ==")
            print(E[["antibiotic", "n", "pct_resistant", "acc_logistic", "acc_ballm", "ballm_only_correct",
                     "logistic_only_correct", "mcnemar_p", "mcc_logistic", "mcc_ballm",
                     "auc_logistic", "auc_ballm"]].round(3).to_string(index=False))
            print("Pooled over antibiotics (isolate-cluster bootstrap):", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pooled.items()})
            pooled_rows.append(dict(dataset=tag, **pooled))
            if len(E) > 2:
                print(across_antibiotics(E).round(4).to_string(index=False))
    pd.DataFrame(pooled_rows).to_csv(os.path.join(a.out, "pooled_accuracy.csv"), index=False)


if __name__ == "__main__":
    main()
