# postdictive_analyses

Do GPT‑2‑XL probability measures predict the **N400** brain response to nouns read in
`CONTEXT ADJECTIVE NOUN` sentences? The repo computes two candidate measures —

- **postdictive probability** `P(ADJ | NOUN, CONTEXT)` — back‑inference of the adjective once
  the noun is seen, and
- **CPMI** `log P(N | CTX, ADJ) − log P(N | CTX)` — the mutual information between adjective
  and noun —

and tests them against human cloze, GPT cloze, GloVe distance, and context‑free association
as predictors of N400 amplitude in linear mixed‑effects models.

## Layout

- **`src/`** — Python, builds the predictors with GPT‑2‑XL / GloVe:
  - `compute_postdictive.py` — postdictive probability + the candidate continuations it sums over.
  - `filter_adjective_candidates.py` (+ `adjective_info.py`) — restrict that candidate set to adjectives.
  - `compute_cpmi.py` — CPMI (`--input/--output` for full‑vocab or adjective‑only variants).
  - `compute_gpt_predictors.py` — GPT cloze and context‑free probabilities.
  - `compute_glove_distance.py` — GloVe adjective–noun distance.
- **`analysis/`** — R (`lme4`) mixed models, the actual results:
  - `scale_comparisons/` — linear‑vs‑log re‑analyses of the update, CPMI and postdictive terms.
  - `models/` — baseline, CPMI, postdictive, adjective‑only, and semantic‑control models.
  - `model_selection.R` — stepwise AIC/BIC selection.
  - `correlations.R` — predictor correlations (figures → `figures/`).
- **`validation/`** — `validate_against_paper.py` (GPT‑2‑XL reproduces the study's
  probabilities, r ≈ 0.9999) and `compare_thresholds.py` (numerical stability, why log‑space).
- **`notebooks/`** — marimo explorer for postdictive by condition.

## Quickstart

Run everything from the repo root; all paths are `data/…`, figures go to `figures/`.

```bash
conda env create -f environment.yml
conda activate postdictive_analyses
python -m nltk.downloader wordnet omw-1.4

# 1) build predictors into data/ (see data/README.md for required inputs)
python src/compute_postdictive.py        # set READ_MOST_PROBABLE=False on the first run
python src/filter_adjective_candidates.py
python src/compute_cpmi.py
python src/compute_gpt_predictors.py
python src/compute_glove_distance.py

# 2) run the analyses
Rscript analysis/models/cpmi.R
Rscript analysis/model_selection.R
```

## Findings

- **CPMI is the most robust N400 predictor**; the selected model is
  `controls + c_logp_cpmi + c_p_preadj + c_p_update`.
- GPT‑2‑XL probabilities can substitute for human cloze norms.
- Probabilities are best modelled in **log space**; the linear postdictive is threshold‑sensitive.
- The adjective's own predictability, GloVe distance, and context‑free association do **not**
  predict the noun N400.
