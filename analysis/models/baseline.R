# Reproduction of the model from the article

library(data.table)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400.csv")
additional_dat <- fread("data/additional_predictors.csv")
dat <- merge(dat, additional_dat, by = c("Item", "noun", "adj"), all.x = TRUE)

# Factors
dat[, Item := factor(Item)]
dat[, Subject := factor(Subject)]

# Z-scales for lexical/context controls (match what you did above)
if (!"s_concr" %in% names(dat))          dat[, s_concr := as.numeric(scale(concr_noun))]
if (!"s_pld20" %in% names(dat))          dat[, s_pld20 := as.numeric(scale(pld20_noun))]
if (!"s_logfreq" %in% names(dat))        dat[, s_logfreq := as.numeric(scale(log(freq_noun + 1)))]
if (!"s_ctx_n_words" %in% names(dat))    dat[, s_ctx_n_words := as.numeric(scale(ctx_n_words))]

# Centered baselines & CP covariates (these typically already exist in your file)
if (!"c_preadj_bline" %in% names(dat))   dat[, c_preadj_bline := preadj_bline - mean(preadj_bline, na.rm=TRUE)]
if (!"c_prenoun_bline" %in% names(dat))  dat[, c_prenoun_bline := prenoun_bline - mean(prenoun_bline, na.rm=TRUE)]
if (!"c_p_preadj" %in% names(dat))       dat[, c_p_preadj := as.numeric(scale(p_preadj, scale = FALSE))]


if (!"c_logp_adj" %in% names(dat))       dat[, c_logp_adj := as.numeric(scale(gpt_logp_adj, scale = FALSE))]
if (!"c_p_adj" %in% names(dat))          dat[, c_p_adj := as.numeric(scale(exp(gpt_logp_adj), scale = FALSE))]

dat[, c_p_update := as.numeric(scale(p_postadj - p_preadj, scale = FALSE))]
if (!"c_p_update_gpt" %in% names(dat))   dat[, c_p_update_gpt := as.numeric(scale(p_postadj_gpt - p_preadj_gpt, scale = FALSE))]

if (!"c_p_preadj_gpt" %in% names(dat))   dat[, c_p_preadj_gpt := as.numeric(scale(p_preadj_gpt, scale = FALSE))]

# CP update with the same neg/pos ratio 
# coef_neg <- 1
# if (!"p_update" %in% names(dat))         dat[, p_update := p_postadj - p_preadj]
# dat[, p_update2 := p_update]
# dat[p_update < 0, p_update2 := p_update2 * coef_neg]
# dat[, c_p_update2 := p_update2 - mean(p_update2, na.rm=TRUE)]

# ---- BASELINE MODDEL ----
fm <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_gpt + c_p_update_gpt +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_gpt + c_p_update_gpt || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_gpt + c_p_update_gpt || Item)

m_baseline <- lmer(
  fm,
  data   = dat,
)

summary(m_baseline)
