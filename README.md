# postdictive_analyses

Do GPT‑2‑XL probability measures predict the **N400** brain response to nouns read in
`CONTEXT ADJECTIVE NOUN` sentences? This repo computes two candidate measures —

- **postdictive probability** `P(ADJ | NOUN, CONTEXT)` — Bayesian back‑inference of the
  adjective once the noun is seen, and
- **CPMI** `log P(N | CTX, ADJ) − log P(N | CTX)` — the conditional pointwise mutual
  information between the adjective and the noun —

and tests them (against human cloze probability, GPT cloze, GloVe distance, and context‑free
association) as predictors of N400 amplitude in linear mixed‑effects models.

These scripts are the cleaned‑up subset of the thesis work that produced the
**`Magisterka 09.10`** and **`16.10`** progress reports. Earlier prototypes and a superseded
GPT‑2 pipeline were left out.

## Pipeline

```
data/dataset.csv ──┐
                   ├─ src/compute_postdictive.py ──► data/most_probable_after_ctx.csv, data/postdictive.csv
                   │        │
                   │        └─ src/filter_adjective_candidates.py ─► *_adj_only candidates
                   │                                                 └─(re‑run postdictive)─► data/postdictive_adj_only.csv
                   ├─ src/compute_cpmi.py ─────────► data/postdictive_cpmi.csv (+ _adj_only)
                   └─ src/compute_gpt_predictors.py ► data/additional_predictors.csv

data/data noun n400.csv ─ src/compute_glove_distance.py ─► data/data noun n400_glove.csv

  the CSVs above  ──►  analysis/*.R  (lme4 mixed models = the results in the reports)
```

Convention: **run every script from the repo root**; all paths are `data/…` and figures go
to `figures/`.

## Scripts and how they map to the reports

### `src/` — build the predictors (Python, GPT‑2‑XL / GloVe)

| Script | Original | Computes → output |
|---|---|---|
| `compute_postdictive.py` | `postdictive2.py` | Enumerates likely continuations (trie, `T=1e-6`) and postdictive `P(ADJ|N,CTX)` → `postdictive.csv`, `most_probable_after_ctx.csv` |
| `filter_adjective_candidates.py` (+ `adjective_info.py`) | `adj_only.py` | WordNet‑filters the candidate set to adjectives (adjective‑only denominator) |
| `compute_cpmi.py` | `cpmi.py` | Adds `logp_cpmi = logp_n_given_ctx_adj − logp_denominator`. `--input/--output` produce full‑vocab or adj‑only variants |
| `compute_gpt_predictors.py` | `additional_predictors.py` | GPT cloze `P(N|CTX)`, `P(N|CTX+ADJ)`, and context‑free `P(N|"This is the "+ADJ)` / `P(ADJ N|"This is the ")` → `additional_predictors.csv` |
| `compute_glove_distance.py` | `glove_distance.py` | GloVe cosine distance between adjective and noun → `data noun n400_glove.csv` |

### `analysis/scale_comparisons/` — ≈ report **09.10** (linear‑vs‑log re‑analyses)

| Script | Original | Report section |
|---|---|---|
| `update_scales.R` | `p_update_log.R` | "p_update — different scales" |
| `cpmi_update_scales.R` | `cpmi_p_update_log.R` | "cpmi — re‑analysis / different scales" |
| `postdictive_update_scales.R` | `postdictive_p_update_log.R` | "postdictive — re‑analysis", "p_update together with postdictive" |
| `postdictive_asymmetric.R` | `postdictive1_log.R` | asymmetric (signed) update variant |

### `analysis/models/` + top‑level — ≈ report **16.10** (model building)

| Script | Original | Report section |
|---|---|---|
| `models/baseline.R` | `baseline.R` | control model, human‑cloze (CP) vs GPT predictors |
| `models/cpmi.R` | `cpmi.R` | CPMI models (the strongest predictor) |
| `models/postdictive.R` | `postdictive1.R` | "postdictive" — postdictive vs CPMI |
| `models/adjective_predictor.R` | `padj_as_predictor.R` | "P(adj \| ctx) added to the model" |
| `models/semantic_controls.R` | `adj_measures.R` | "Adjective + Noun (no context)" — GloVe & context‑free |
| `model_selection.R` | `model_comparison.R` | "Model comparison (CP)" — stepwise AIC/BIC |
| `correlations.R` | `correlation.R` | "Correlation log_cpmi & p_update", "Correlation GPT probabilities" (writes PNGs to `figures/`) |

### `validation/` — checks that justify the method

| Script | Original | Purpose |
|---|---|---|
| `validate_against_paper.py` | `misc/check_correlation.py` | GPT‑2‑XL reproduces the study's probabilities (r ≈ 0.9999 for `log P(adj|ctx)`) — basis of report 25.09 |
| `compare_thresholds.py` | `compare_old_new.py` | Numerical stability across thresholds `T` — why log‑space is used (report 02.10) |

### `notebooks/`

`postdictive_explorer.py` (`visualizations/postdictive_analysis.py`) — marimo notebook for
inspecting postdictive by experimental condition.

## Quickstart

```bash
conda env create -f environment.yml
conda activate postdictive_analyses
python -m nltk.downloader wordnet omw-1.4      # for adjective filtering

# 1) build predictors (writes into data/) — see data/README.md for required inputs
python src/compute_postdictive.py              # set READ_MOST_PROBABLE=False on first run
python src/filter_adjective_candidates.py
python src/compute_cpmi.py                                              # full-vocab CPMI
python src/compute_cpmi.py --input data/postdictive_adj_only.csv \
                           --output data/postdictive_cpmi_adj_only.csv  # adj-only CPMI
python src/compute_gpt_predictors.py
python src/compute_glove_distance.py

# 2) run the mixed-effects analyses
Rscript analysis/models/cpmi.R
Rscript analysis/model_selection.R
# ...etc
```

See [`data/README.md`](data/README.md) for the input files you must provide (not committed).

## Key takeaways from the reports

- **CPMI is the most robust N400 predictor**, outperforming the postdictive measure and raw
  GPT cloze; the selected model is `controls + c_logp_cpmi + c_p_preadj + c_p_update`.
- GPT‑2‑XL probabilities can substitute for human cloze norms.
- Probabilities are best modelled in **log space**; the linear postdictive is
  threshold‑sensitive.
- The adjective's own predictability, GloVe distance, and context‑free association do **not**
  predict the noun N400.
