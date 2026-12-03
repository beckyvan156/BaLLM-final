# -*- coding: utf-8 -*-
"""
Summarise the BaLLM-KG construction pipeline and draw a blinded sample for expert review.

1. Funnel: Gemini queries -> removed by exclusion phrases -> graded by DeepSeek -> final edges,
   with the number of edges labelled by keyword rules and by the deepseek-r1:14b re-prompt.
2. Grounding: number of retrieved web sources per edge, segment-level grounding confidence
   scores, and the source domains Gemini cited.
3. Expert-review sample: a random sample stratified by evidence grade (doripenem excluded
   because it was already reviewed) plus pairs the pipeline rejected as "no relationship",
   showing only the gene and the antibiotic. Reviewers are blinded to all LLM output (Gemini
   text and DeepSeek grade) and to model results; the key is a separate file.

Usage: python code/kg_pipeline_summary.py [--kegg KEGG_orthology.txt]
"""
import argparse, collections, json, os, re
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUSION = ["i was unable to", "no direct evidence", "no direct relationship", "not directly link",
             "not provide a direct", "i am unable to", "not indicate a direct relationship",
             "no direct connection", "not directly impact", "can't provide a direct link",
             "no direct literature", "difficult to make a definitive connection",
             "is not explicitly detailed", "cannot be established", "not be directly involved"]
RULE_LABELS = {"Strong Evidence", "Moderate Evidence", "Weak Evidence", "Evidence against resistance"}
GRADE = {3: "strong", 2: "moderate", 1: "weak", 0: "none", -1: "against"}


def items(x):
    return (x.get("items") or []) if isinstance(x, dict) else (x if isinstance(x, list) else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemini", default=os.path.join(REPO, "gemini_results", "gemini_results_parsed.json"))
    ap.add_argument("--kegg", default=None, help="KEGG orthology table (K number <tab> description)")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "reproduce"))
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    kg = pd.read_csv(os.path.join(REPO, "results", "final_kg.csv"))
    txt = pd.read_csv(os.path.join(REPO, "results", "text_final_kg_from_LLM.csv"))
    txt.columns = ["Key", "deepseek_output"]
    data = json.load(open(a.gemini))
    symbol = {}
    if a.kegg and os.path.exists(a.kegg):
        for line in open(a.kegg, encoding="utf-8"):
            p = line.rstrip("\n").split("\t", 1)
            if len(p) == 2:
                symbol[p[0]] = p[1]

    # ---- 1. funnel ----
    text, excluded = {}, set()
    for k, v in data.items():
        t = v["candidates"]["items"][0]["content"]["parts"]["items"][0]["text"]
        text[k] = t
        if any(p in re.sub(r"\*", "", t).lower() for p in EXCLUSION):
            excluded.add(k)
    # edges are stored in query order; rule-labelled and re-prompted edges were appended at the end
    abx = kg["antibiotic"].tolist()
    breaks = [i for i in range(1, len(abx)) if abx[i] < abx[i - 1]]
    reprompted = kg.iloc[breaks[-1]:] if breaks else kg.iloc[0:0]
    rule = txt.iloc[breaks[0]:breaks[-1]] if len(breaks) > 1 else txt.iloc[0:0]
    rule = rule[rule["deepseek_output"].isin(RULE_LABELS)]
    funnel = collections.OrderedDict([
        ("antibiotics", kg["antibiotic"].nunique()),
        ("genes queried (KEGG orthology groups)", len({k.split("_")[1] for k in data})),
        ("Gemini queries (gene-antibiotic pairs)", len(data)),
        ("removed by no-relationship exclusion phrases", len(excluded)),
        ("passed to DeepSeek-R1 (8b)", len(data) - len(excluded)),
        ("removed after DeepSeek ('No direct evidence')", len(data) - len(excluded) - len(kg)),
        ("final BaLLM-KG edges", len(kg)),
        ("  labelled directly by deepseek-r1:8b", len(kg) - len(rule) - len(reprompted)),
        ("  labelled by keyword rules", len(rule)),
        ("  re-prompted with deepseek-r1:14b", len(reprompted)),
    ])
    for g, n in kg["Score"].map(GRADE).value_counts().items():
        funnel[f"  grade: {g}"] = int(n)
    pd.Series(funnel, name="count").to_csv(os.path.join(a.out, "kg_funnel.csv"), header=True)
    print(pd.Series(funnel).to_string())
    print("\nRe-prompted edges:\n", reprompted.merge(txt, on="Key")[["Key", "Score", "deepseek_output"]].to_string(index=False))

    # ---- 2. grounding ----
    n_src, conf, dom = [], [], collections.Counter()
    for k in kg["Key"]:
        gm = data[k]["candidates"]["items"][0].get("grounding_metadata")
        chunks = items(gm.get("grounding_chunks")) if isinstance(gm, dict) else []
        n_src.append(len(chunks))
        for c in chunks:
            if isinstance(c.get("web"), dict):
                dom[c["web"].get("title")] += 1
        for s in (items(gm.get("grounding_supports")) if isinstance(gm, dict) else []):
            conf += [float(x) for x in items(s.get("confidence_scores"))]
    n_src, conf = np.array(n_src), np.array(conf)
    print(f"\nEdges with >=1 retrieved source: {(n_src > 0).sum()}/{len(n_src)} ({(n_src > 0).mean():.1%}); "
          f"median sources per edge {np.median(n_src):.0f} (IQR {np.percentile(n_src, 25):.0f}-{np.percentile(n_src, 75):.0f})")
    print(f"Grounding confidence scores: n={len(conf)}, median {np.median(conf):.3f} "
          f"(IQR {np.percentile(conf, 25):.3f}-{np.percentile(conf, 75):.3f}), {np.mean(conf >= 0.8):.1%} >= 0.8")
    D = pd.DataFrame(dom.most_common(), columns=["domain", "citations"])
    D["share"] = D["citations"] / D["citations"].sum()
    D.to_csv(os.path.join(a.out, "kg_grounding_source_domains.csv"), index=False)
    print(D.head(12).round(3).to_string(index=False))

    # ---- 3. blinded expert-review sample ----
    rng = np.random.default_rng(a.seed)
    pool = kg[kg["antibiotic"] != "doripenem"]
    picks = []
    for score, n in [(3, 40), (2, 40), (1, 30), (-1, 30)]:
        sub = pool[pool["Score"] == score]
        picks.append(sub.iloc[rng.choice(len(sub), min(n, len(sub)), replace=False)])
    S = pd.concat(picks)[["Key", "antibiotic", "gene", "Score"]]
    rej = sorted(k for k in excluded if not k.startswith("doripenem_"))
    rej = [rej[i] for i in rng.choice(len(rej), 30, replace=False)]
    R = pd.DataFrame({"Key": rej, "antibiotic": [k.split("_")[0] for k in rej],
                      "gene": [k.split("_")[1] for k in rej], "Score": np.nan})
    S = pd.concat([S, R]).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    S.insert(0, "item", range(1, len(S) + 1))
    S["kegg_annotation"] = S["gene"].map(symbol)
    key = S[["item", "Key", "Score"]].copy()
    key["pipeline_grade"] = key["Score"].map(GRADE).fillna("rejected: no relationship")
    blind = S.drop(columns=["Score", "Key"]).rename(columns={"gene": "kegg_ko", "kegg_annotation": "gene_name"})
    for col in ["true_association (yes / no / uncertain)", "evidence_grade (strong / moderate / weak / none / against)",
                "comments"]:
        blind[col] = ""
    rubric = pd.DataFrame({"field": [
        "true_association", "evidence_grade", "blinding", "procedure"],
        "instruction": [
            "Is there an established mechanism by which this gene (KEGG orthology group) contributes to resistance to this antibiotic? yes / no / uncertain.",
            "strong = direct, well-established mechanism; moderate = plausible or reported with qualifiers; weak = indirect or anecdotal; none = no known link; against = evidence that the gene does not contribute or is linked to susceptibility.",
            "Only the gene and the antibiotic are shown. No LLM output (evidence text or grade) and no model result is provided. Items include pairs of every pipeline grade and pairs the pipeline rejected, in random order.",
            "Each reviewer completes a separate copy independently; disagreements are resolved by discussion after agreement (Cohen's kappa) is computed."]})
    with pd.ExcelWriter(os.path.join(a.out, "expert_review_sample_BLINDED.xlsx")) as w:
        rubric.to_excel(w, sheet_name="rubric", index=False)
        blind.to_excel(w, sheet_name="items", index=False)
    key.to_csv(os.path.join(a.out, "expert_review_sample_KEY.csv"), index=False)
    print(f"\nExpert-review sample: {len(S)} items ->", os.path.join(a.out, "expert_review_sample_BLINDED.xlsx"))
    print(key["pipeline_grade"].value_counts().to_string())


if __name__ == "__main__":
    main()
