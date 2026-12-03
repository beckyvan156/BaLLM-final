# -*- coding: utf-8 -*-
"""
BaLLM-Model: hierarchical Bayesian logistic regression with priors from BaLLM-KG.

For each antibiotic the script fits, on the Antibiogram training set,
  * a logistic regression (scikit-learn), and
  * a Bayesian logistic regression with one of three priors on the gene coefficients:
      random : beta_j ~ N(0, 1)
      llm    : beta_j ~ N(mu_j, 1), where mu_j is the evidence score of gene j in BaLLM-KG
      full   : beta_j = mu_j + tau * (theta[g(j)] + eps_j), with ordered group-level latent
               variables theta and eps_j ~ N(0, delta)   (the model reported as BaLLM-Model)
    sampled with NUTS or with random-walk Metropolis-Hastings (RWMH).
It then reports the accuracy on the held-out test set and saves the fitted models.

Inputs
  results/final_kg.csv                               BaLLM-KG (columns antibiotic, gene, Score)
  data/{antibiotic}_X_train_valid_labeled.csv        training set (sample_id, one column per gene)
  data/{antibiotic}_y_train_labeled.csv              training labels (sample_id, phenotype)
  data/{antibiotic}_X_test_valid_labeled.csv, data/{antibiotic}_y_test_labeled.csv   test set
The training and test sets are an 80/20 split of the Antibiogram isolates for each antibiotic
(train_test_split(test_size=0.2, stratify=y, random_state=42)), made after removing genes that
are constant across isolates and keeping the genes present in BaLLM-KG for that antibiotic.

Outputs (in --out, default results/KG model parameters)
  {antibiotic}_gene_strength.csv            genes of the model and their evidence scores
  {antibiotic}_logistic_model.pkl           fitted logistic regression
  {antibiotic}_posterior_params_2.5.npz     posterior samples of the coefficients and intercept
  accuracy_summary.csv                      test accuracy of both models for each antibiotic
(the posterior file is written only for the default model: --prior full --sampler rwmh)

Usage
  python code/bayesian_logistic_modeling.py                          # BaLLM-Model, all antibiotics
  python code/bayesian_logistic_modeling.py --antibiotics doripenem
  python code/bayesian_logistic_modeling.py --prior llm --sampler nuts --out results/refit_llm_nuts

The models deposited with the paper were fitted without a random seed. A refit therefore gives
posterior samples that are close to, but not identical with, the deposited ones. Use --seed to
make a new fit repeatable.
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as at
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAU = 1.0      # overall prior strength
DELTA = 2.5    # standard deviation of the gene-level deviations eps
THRESHOLD = 0.5


def load_antibiotic(abx, data_dir, final_kg):
    """Training and test sets of one antibiotic, with the evidence score of each gene."""
    X_train = pd.read_csv(os.path.join(data_dir, f"{abx}_X_train_valid_labeled.csv"))
    y_train = pd.read_csv(os.path.join(data_dir, f"{abx}_y_train_labeled.csv"))
    X_test = pd.read_csv(os.path.join(data_dir, f"{abx}_X_test_valid_labeled.csv"))
    y_test = pd.read_csv(os.path.join(data_dir, f"{abx}_y_test_labeled.csv"))
    assert (X_train["sample_id"].values == y_train["sample_id"].values).all()
    assert (X_test["sample_id"].values == y_test["sample_id"].values).all()
    genes = [c for c in X_train.columns if c != "sample_id"]
    kg = final_kg[final_kg["antibiotic"] == abx]
    mu_dict = dict(zip(kg["gene"], kg["Score"]))
    mu = np.array([mu_dict[g] for g in genes])
    return (genes, mu,
            X_train[genes].values.astype(float), y_train["phenotype"].values.astype(int),
            X_test[genes].values.astype(float), y_test["phenotype"].values.astype(int))


def fit_bayesian(X_train, y_train, mu, prior="full", sampler="rwmh", seed=None, progressbar=False):
    """Fit the Bayesian logistic regression and return posterior samples (beta, beta0)."""
    n_genes = X_train.shape[1]
    with pm.Model():
        beta0 = pm.Normal("beta0", mu=0, sigma=5)
        if prior == "random":
            beta = pm.Normal("beta", mu=0, sigma=1, shape=n_genes)
        elif prior == "llm":
            beta = pm.Normal("beta", mu=mu, sigma=1, shape=n_genes)
        elif prior == "full":
            group_idx = pd.factorize(mu)[0]          # group of each gene (genes with the same score)
            n_groups = len(np.unique(mu))
            theta_group_unordered = pm.Normal("theta_group_unordered", mu=0, sigma=1, shape=n_groups)
            ordered_theta = pm.Deterministic("ordered_theta", at.sort(theta_group_unordered))
            eps = pm.Normal("eps", mu=0, sigma=DELTA, shape=n_genes)
            beta = pm.Deterministic("beta", mu + TAU * (ordered_theta[group_idx] + eps))
        else:
            raise ValueError(prior)
        logits = beta0 + pm.math.dot(X_train, beta)
        pm.Bernoulli("A_obs", logit_p=logits, observed=y_train)
        if sampler == "rwmh":
            trace = pm.sample(1000, tune=1000, step=pm.Metropolis(), return_inferencedata=True,
                              progressbar=progressbar, random_seed=seed)
        elif sampler == "nuts":
            trace = pm.sample(1000, tune=1000, target_accept=0.95, return_inferencedata=True,
                              progressbar=progressbar, random_seed=seed)
        else:
            raise ValueError(sampler)
    posterior_beta = trace.posterior["beta"].stack(draws=("chain", "draw")).values
    posterior_beta0 = trace.posterior["beta0"].stack(draws=("chain", "draw")).values
    return posterior_beta, posterior_beta0, trace


def predict_probability(X, posterior_beta, posterior_beta0):
    """Posterior mean probability of resistance for each isolate."""
    logits = posterior_beta0 + X @ posterior_beta
    return (1 / (1 + np.exp(-logits))).mean(axis=1)


def run_model_for_all_antibiotics(antibiotics, final_kg, data_dir, output_dir,
                                  prior="full", sampler="rwmh", seed=None):
    os.makedirs(output_dir, exist_ok=True)
    default_model = prior == "full" and sampler == "rwmh"
    rows = []
    for abx in antibiotics:
        genes, mu, X_train, y_train, X_test, y_test = load_antibiotic(abx, data_dir, final_kg)

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)
        acc_logistic = accuracy_score(y_test, clf.predict(X_test))

        posterior_beta, posterior_beta0, _ = fit_bayesian(X_train, y_train, mu, prior, sampler, seed)
        p_test = predict_probability(X_test, posterior_beta, posterior_beta0)
        acc_bayes = accuracy_score(y_test, (p_test > THRESHOLD).astype(int))
        auc_bayes = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) == 2 else np.nan

        if default_model:
            pd.DataFrame({"gene": genes, "mu": mu}).to_csv(
                os.path.join(output_dir, f"{abx}_gene_strength.csv"), index=False)
            with open(os.path.join(output_dir, f"{abx}_logistic_model.pkl"), "wb") as f:
                pickle.dump(clf, f)
            np.savez(os.path.join(output_dir, f"{abx}_posterior_params_2.5.npz"),
                     posterior_beta=posterior_beta, posterior_beta0=posterior_beta0)
        rows.append({"antibiotic": abx, "n_train": len(y_train), "n_genes": len(genes),
                     "n_test": len(y_test), "prior": prior, "sampler": sampler,
                     "logistic_accuracy": acc_logistic, "bayesian_accuracy": acc_bayes,
                     "bayesian_auc": auc_bayes})
        print(f"{abx}: logistic {acc_logistic:.3f}, Bayesian ({prior}, {sampler}) {acc_bayes:.3f}", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(output_dir, "accuracy_summary.csv"), index=False)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", default=os.path.join(REPO, "results", "final_kg.csv"))
    ap.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "KG model parameters"))
    ap.add_argument("--antibiotics", default=None, help="comma-separated list; default: all in BaLLM-KG")
    ap.add_argument("--prior", choices=["random", "llm", "full"], default="full")
    ap.add_argument("--sampler", choices=["rwmh", "nuts"], default="rwmh")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    final_kg = pd.read_csv(a.kg)
    antibiotics = a.antibiotics.split(",") if a.antibiotics else sorted(final_kg["antibiotic"].unique())
    run_model_for_all_antibiotics(antibiotics, final_kg, a.data_dir, a.out, a.prior, a.sampler, a.seed)


if __name__ == "__main__":
    main()
