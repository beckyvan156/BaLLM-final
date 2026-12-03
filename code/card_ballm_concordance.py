# -*- coding: utf-8 -*-
"""
Edge-level agreement between BaLLM-KG (LLM-derived) and CARD (curated) gene-antibiotic
associations, in response to the reviewer request to validate the LLM outputs against a
trusted source and report an agreement rate.

Both knowledge graphs are compared at the SAME granularity -- KEGG-orthology gene FAMILY x
antibiotic edges -- because a BaLLM-KG edge is (K-number, antibiotic) whereas CARD catalogues
individual alleles (e.g., TEM-127, OXA-23). CARD allele associations are therefore collapsed
to their KEGG gene family:
    CARD gene name --(aro_id_to_name.csv)--> ARO --(VAMP.ARO_Accession.merged.txt)--> K-number
giving CARD (K-number, antibiotic) edges directly comparable to BaLLM-KG edges.

Metric: recall of CARD edges recovered by BaLLM-KG (i.e., of CARD's curated gene-family x
antibiotic associations, the fraction that BaLLM-KG also contains). Jaccard is printed for
completeness but is low by design because BaLLM-KG contains far more edges than CARD (coverage
expansion, Figure 4); recall-of-CARD is the appropriate agreement measure here.

Note on granularity: Figure 4 counts CARD genes at the individual-allele level, whereas this
analysis operates at the gene-family level to match BaLLM-KG's edge granularity; the two are
therefore reported at different granularities by design.
"""
import os
import re
import sys
import pandas as pd

# Paths. Run from anywhere; the repository root is taken from this file's location.
# The CARD mapping files are not part of the repository: set the CARD_DIR environment variable to
# the folder that holds VAMP.ARO_Accession.merged.txt and card-ontology/aro_id_to_name.csv.
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.environ.get("CARD_DIR")
if not C or not os.path.isdir(C):
    sys.exit("Set CARD_DIR to the folder with the CARD mapping files")

FINAL_KG  = os.path.join(L, "results", "final_kg.csv")
if not os.path.exists(FINAL_KG):
    FINAL_KG = os.path.join(L, "final_kg.csv")
VAMP_ARO  = os.path.join(C, "VAMP.ARO_Accession.merged.txt")          # K-number.variant -> ARO(s)
ARO_NAME  = os.path.join(C, "card-ontology", "aro_id_to_name.csv")    # ARO_ID -> Name
CARD_PRED = os.path.join(L, "results", "CARD_prediction_results.csv") # CARD paths (gene -> antibiotic)
OUT       = os.path.join(L, "results", "card_ballm_EDGE_concordance.csv")

# ---------- ARO -> KEGG K-number (base) ----------
va = pd.read_csv(VAMP_ARO, sep="\t", header=None, names=["gt", "ARO"])
aro2kbase = {}
for _, r in va.iterrows():
    kb = str(r["gt"]).split(".")[0].strip()
    for aro in str(r["ARO"]).split(","):
        aro = aro.strip()
        if aro.startswith("ARO"):
            aro2kbase.setdefault(aro, set()).add(kb)

# ---------- CARD gene name -> ARO ----------
an = pd.read_csv(ARO_NAME, encoding="latin-1")
name2aro = {str(n).strip().lower(): str(i).strip()
            for i, n in zip(an["ARO_ID"], an["Name"])}

# ---------- BaLLM-KG edges: (K-number, antibiotic) ----------
fk = pd.read_csv(FINAL_KG)
ballm_edges = {(str(r["gene"]).split(".")[0].strip(), str(r["antibiotic"]).strip().lower())
               for _, r in fk.iterrows()}

# ---------- CARD edges collapsed to (K-number, antibiotic) ----------
cp = pd.read_csv(CARD_PRED)
pat = re.compile(r"->contains->(.+?)->confers resistance to antibiotic->(.+)")
card_edges, card_unmapped = set(), 0
for p in cp["path"].dropna():
    for seg in str(p).split(","):
        m = pat.search(seg.strip())
        if not m:
            continue
        gene, abx = m.group(1).strip().lower(), m.group(2).strip().lower()
        aro = name2aro.get(gene)
        kbs = aro2kbase.get(aro) if aro else None
        if kbs:
            for kb in kbs:
                card_edges.add((kb, abx))
        else:
            card_unmapped += 1

# ---------- restrict to antibiotics present in both, then score ----------
abx_both = {a for _, a in card_edges} & {a for _, a in ballm_edges}
CE = {e for e in card_edges if e[1] in abx_both}
BE = {e for e in ballm_edges if e[1] in abx_both}
matched = CE & BE

print(f"CARD edges  (K-family, antibiotic): {len(CE)}")
print(f"BaLLM edges (K-family, antibiotic): {len(BE)}")
print(f"Matched (in both): {len(matched)}")
print(f"Recall of CARD edges recovered by BaLLM: {len(matched)}/{len(CE)} = {len(matched)/len(CE):.1%}")
print(f"Jaccard(CARD, BaLLM): {len(matched)}/{len(CE | BE)} = {len(matched)/len(CE | BE):.1%}")
print(f"(CARD allele-edges not mappable to a K-family: {card_unmapped})")

rows = []
for a in sorted(abx_both):
    c = {e for e in CE if e[1] == a}
    b = {e for e in BE if e[1] == a}
    rows.append({"antibiotic": a, "card_edges": len(c), "ballm_edges": len(b),
                 "matched": len(c & b),
                 "recall_of_card": round(len(c & b) / len(c), 3) if c else None})
res = pd.DataFrame(rows).sort_values("card_edges", ascending=False)
pd.set_option("display.width", 140)
print("\n" + res.to_string(index=False))
res.to_csv(OUT, index=False)
print("saved ->", OUT)
