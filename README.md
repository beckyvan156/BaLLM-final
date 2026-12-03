# BaLLM: Bayesian Large Language Model Framework

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

[Project Website](https://cdc.biohpc.swmed.edu/ballm/intro) | [Paper (coming soon)]()

---

## Overview

Antimicrobial resistance (AMR) is a growing global health crisis. Predicting antibiotic resistance from whole-genome sequencing (WGS) data is critical for clinical decision-making, but current approaches either rely on manually curated databases like CARD that miss novel resistance mechanisms, or use machine learning models that lack interpretability and biological grounding.

BaLLM addresses this by combining large language models (LLMs) with Bayesian statistical modeling. First, LLMs (Gemini 2.0 Flash and DeepSeek) extract gene-antibiotic resistance associations from scientific literature, scoring each association as Strong, Moderate, Weak, or Against. These scores form a knowledge graph of 2,598 gene-antibiotic associations across 29 antibiotics. The knowledge graph then informs ordered priors in a Bayesian hierarchical logistic regression model, where genes with stronger evidence receive higher prior means.

On external validation datasets, BaLLM with RWMH sampling substantially outperforms standard logistic regression, achieving 84% accuracy vs 46% for cefepime and 85% vs 47% for meropenem on the Shelburne dataset.

---

## Pipeline

![BaLLM Pipeline](manuscript/figures/BaLLM_pipeline.png)

---

## Repository Structure

```
BaLLM/
├── code/
│   ├── bayesian_logistic_modeling.py       # BaLLM-Model: priors, model fitting, prediction
│   ├── reproduce_results.py                # Recomputes the reported performance and statistical tests
│   ├── plot_accuracy_figures.py            # Supplementary accuracy figures
│   ├── mcmc_diagnostics.py                 # Convergence diagnostics for the samplers
│   ├── simulation_logistic_regression.py   # Simulation study of the logistic regression framework
│   ├── gemini_deepseek_KGmatrix.py         # BaLLM-KG: evidence grading of Gemini output with DeepSeek-R1
│   ├── openai_deepseek_KGmatrix.py         # Comparison knowledge graph from OpenAI o3 output
│   ├── kg_grade_validation.py              # Evidence grades versus observed data and CARD
│   ├── card_ballm_concordance.py           # Concordance of BaLLM-KG with CARD
│   ├── kg_pipeline_summary.py              # Counts for each step of the BaLLM-KG pipeline
│   └── examples/
│       └── load_and_run_model.ipynb        # Applying the pre-trained models to new data
├── gemini_openai_prompt/                   # Query scripts and prompts for Gemini and OpenAI
├── data/                                   # Antibiogram training and test sets; bacteremia and ARIsolate genotype and phenotype files
├── results/
│   ├── final_kg.csv                        # BaLLM-KG (2,598 gene-antibiotic associations)
│   ├── reproduce/                          # Output of reproduce_results.py
│   └── KG model parameters/                # Pre-trained models (download from Zenodo, see below)
├── docs/                                   # GitHub Pages site
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/beckyvan156/BaLLM-final.git
cd BaLLM-final
pip install -r requirements.txt
```

**Note:** Requires Python 3.10+. PyMC requires a C compiler; see the [PyMC installation docs](https://www.pymc.io/projects/docs/en/latest/installation.html) for platform-specific instructions.

---

## Quick Start

See the notebook [`code/examples/load_and_run_model.ipynb`](code/examples/load_and_run_model.ipynb) for a complete walkthrough of loading pre-trained models and running predictions on new data.

```python
from code.examples.load_and_run_model import evaluate_all_antibiotics

results_df = evaluate_all_antibiotics(
    test_df_dict=shelburne_bayes_df_dict,
    model_dir="results/KG model parameters"
)
```

**Sample output (bateremia dataset):**

| Antibiotic | % Resistant | Logistic Acc. | Bayesian Acc. |
|---|---|---|---|
| amikacin | 3.70% | 0.9722 | 0.9722 |
| cefepime | 27.32% | 0.4588 | 0.8402 |
| ceftazidime | 26.84% | 0.7684 | 0.8000 |
| meropenem | 15.18% | 0.4712 | 0.8534 |
| tobramycin | 2.78% | 0.9907 | 0.9722 |

---

## Reproducing the Reported Results

`code/reproduce_results.py` recomputes the reported performance from saved files. No result is typed into the script.

**Inputs**

| Input | Location |
|---|---|
| Held-out Antibiogram test sets, one pair of files per antibiotic (`{antibiotic}_X_test_valid_labeled.csv`, `{antibiotic}_y_test_labeled.csv`); the matching training sets are in the same folder | `data/` in this repository |
| Trained models for 29 antibiotics (`{antibiotic}_gene_strength.csv`, `{antibiotic}_logistic_model.pkl`, `{antibiotic}_posterior_params_2.5.npz`) | Zenodo, [10.5281/zenodo.22572751](https://doi.org/10.5281/zenodo.22572751); unzip into `results/KG model parameters/` |

**Run**

```bash
pip install -r requirements.txt
python code/reproduce_results.py
```

**Outputs** (written to `results/reproduce/`)

| File | Content |
|---|---|
| `table2_metrics_and_tests.csv` | Accuracy, sensitivity, specificity, F1, MCC and AUC of logistic regression and BaLLM-Model (RWMH) for each antibiotic, with the exact McNemar test, the DeLong test and paired bootstrap confidence intervals |
| `table2_across_antibiotics.csv` | Wilcoxon signed-rank test across the 29 antibiotics for each metric |
| `pooled_accuracy.csv` | Accuracy pooled over antibiotics, with a confidence interval from a bootstrap that resamples whole isolates |

**Notes**

- The 80/20 train and test split uses a fixed seed (`random_state=42`), so the test sets are fixed.
- To refit the models from the training sets in `data/`, run `python code/bayesian_logistic_modeling.py --out results/refit` (add `--antibiotics doripenem` for a single antibiotic, or `--seed 1` for a repeatable fit). The deposited models were fitted without a random seed, so a refit gives posteriors that are numerically close to, but not identical with, the deposited ones. The deposited posterior samples reproduce the reported values exactly.
- The genotype and phenotype files of the two external datasets (bacteremia: `Shelburne_VAMP.csv`, `Shelburne_phenotype.csv`; ARIsolate: `ARIsolateBank_VAMP.csv`, `ARIsolateBank_phenotype.csv`) are in `data/`. To repeat the external comparison as well, run `python code/reproduce_results.py --external-dir data`, which also writes `external_Shelburne.csv` and `external_ARIsolateBank.csv`.
- The supplementary accuracy figures are drawn by `code/plot_accuracy_figures.py`, which reads `results/reproduce/table2_metrics_and_tests.csv`. The accuracies of the NUTS sampler are stored in `results/nuts_full_constraint_accuracy.csv`; the NUTS posterior draws were not saved.

---

## Code Description

| Script | Description |
|---|---|
| `bayesian_logistic_modeling.py` | BaLLM-Model. For each antibiotic, fits logistic regression and the hierarchical Bayesian logistic regression with priors from BaLLM-KG on the training set (PyMC; RWMH or NUTS sampler; three prior settings), reports test accuracy and saves the fitted models. |
| `plot_accuracy_figures.py` | Draws the supplementary accuracy figures from the output of `reproduce_results.py`. |
| `gemini_deepseek_KGmatrix.py` | Builds BaLLM-KG. Removes Gemini responses that state no relationship, grades each remaining evidence text with DeepSeek-R1 (8b, with 14b for unresolved outputs) as Strong (3), Moderate (2), Weak (1), None (0) or Against (-1), and writes `final_kg.csv`. |
| `openai_deepseek_KGmatrix.py` | Builds the comparison knowledge graph from OpenAI o3 responses with the same grading steps. |
| `gemini_openai_prompt/gemini_grounding.py`, `gemini_openai_prompt/openai_grounding.py` | Send the gene-antibiotic query to Gemini 2.0 Flash (with Google Search grounding) and to OpenAI o3. |
| `mcmc_diagnostics.py` | Convergence diagnostics (R-hat, effective sample size, trace plots) for the NUTS and Metropolis samplers. |
| `simulation_logistic_regression.py` | Simulation study: data are generated from a logistic model with known coefficients and refitted 500 times; reports bias, coverage and AUC. |
| `reproduce_results.py` | Recomputes the reported performance of logistic regression and BaLLM-Model from the saved test sets and models, with paired statistical tests. |
| `kg_grade_validation.py` / `card_ballm_concordance.py` / `kg_pipeline_summary.py` | Validation and summary of BaLLM-KG: agreement of the evidence grades with the observed data, concordance with CARD, and counts for each step of the pipeline. These need files that are not in the repository (CARD mapping files, raw Gemini output, training sets); see the header of each script. |

---

## Knowledge Graph

The knowledge graph ([`results/final_kg.csv`](results/final_kg.csv)) contains 2,598 gene-antibiotic associations across 29 antibiotics. Each entry has the following columns:

- **Key** -- Unique identifier for the gene-antibiotic pair
- **Score** -- Numeric evidence score
- **First Word** -- Evidence category: Strong, Moderate, Weak, or Against
- **antibiotic** -- Target antibiotic
- **gene** -- KEGG orthology ID

---

## Pre-trained Models

Pre-trained models for 29 antibiotics are deposited in Zenodo ([10.5281/zenodo.22572751](https://doi.org/10.5281/zenodo.22572751)). Download the archive and unzip it into `results/KG model parameters/`. For each antibiotic, three files are provided:

- `{antibiotic}_posterior_params_2.5.npz` -- Bayesian posterior parameters (beta coefficients and intercept samples)
- `{antibiotic}_logistic_model.pkl` -- Fitted logistic regression model
- `{antibiotic}_gene_strength.csv` -- Gene list with evidence scores used for that antibiotic

**Supported antibiotics:** amikacin, amoxicillin, amoxicillin-clavulanic acid, ampicillin, ampicillin-sulbactam, aztreonam, cefazolin, cefepime, cefotaxime, cefoxitin, ceftazidime, ceftiofur, ceftriaxone, cefuroxime, chloramphenicol, ciprofloxacin, clindamycin, doripenem, ertapenem, erythromycin, gentamicin, imipenem, kanamycin, levofloxacin, meropenem, piperacillin-tazobactam, tetracycline, tobramycin, trimethoprim-sulfamethoxazole.

---

## Datasets

BaLLM was trained on the NCBI Antibiogram dataset and externally validated on two independent datasets:

- **Bacteremia (Shelburne)** -- Bacteremia clinical isolates from hospitalized cancer patients (Shelburne et al.)
- **ARIsolate (ARIsolateBank)** -- FDA--CDC Antimicrobial Resistance Isolate Bank; the only external cohort containing *Citrobacter freundii*, used for the underrepresented-pathogen case study

---

## Results

![BaLLM vs Logistic Regression](manuscript/figures/ballm_rwmh_vs_logistic.png)

**Key findings:**

- BaLLM with RWMH sampling outperforms standard logistic regression on most antibiotics.
- Largest improvements observed on cefepime (84% vs 46%) and meropenem (85% vs 47%).
- The LLM-derived knowledge graph provides biologically informed priors that improve prediction even when training data is limited.

---

## Citation

If you use BaLLM in your research, please cite:

```bibtex
@article{ballm2026,
  title={BaLLM: Bayesian Large Language Model Framework for Antibiotic Resistance Prediction},
  author={[Authors]},
  journal={[Journal]},
  year={2026}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
