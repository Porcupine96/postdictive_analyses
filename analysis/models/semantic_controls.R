# Reproduction of the model from the article

library(data.table)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400_glove.csv")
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

if (!"c_p_contextfree_noun" %in% names(dat)) dat[, c_p_contextfree_noun := as.numeric(scale(p_contextfree_noun, scale = FALSE))]
if (!"c_logp_contextfree_noun" %in% names(dat)) dat[, c_logp_contextfree_noun := as.numeric(scale(log(p_contextfree_noun), scale = FALSE))]
if (!"c_p_contextfree_both" %in% names(dat)) dat[, c_p_contextfree_both := as.numeric(scale(p_contextfree_both, scale = FALSE))]
if (!"c_logp_contextfree_both" %in% names(dat)) dat[, c_logp_contextfree_both := as.numeric(scale(log(p_contextfree_both), scale = FALSE))]

if (!"c_glove_dist" %in% names(dat)) dat[, c_glove_dist := as.numeric(scale(glove_dist, scale = FALSE))]


fm <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_glove_dist +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_glove_dist || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_glove_dist || Item)

m <- lmer(fm, data = dat)
summary(m)


## # ---- MODEL 1: context free noun ----
## cat("\n=== MODEL 1: Context Free Noun (c_p_contextfree_noun) ===\n")
## fm1 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_p_contextfree_noun +
##   (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_p_contextfree_noun || Subject) +
##   (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_p_contextfree_noun || Item)

## m1 <- lmer(fm1, data = dat)
## summary(m1)

## # ---- MODEL 2: context free noun log ----
## cat("\n=== MODEL 2: Context Free Noun Log (c_logp_contextfree_noun) ===\n")
## fm2 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_logp_contextfree_noun +
##   (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_logp_contextfree_noun || Subject) +
##   (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_logp_contextfree_noun || Item)

## m2 <- lmer(fm2, data = dat)
## summary(m2)

## # ---- MODEL 3: context free both ----
## cat("\n=== MODEL 3: Context Free Both (c_p_contextfree_both) ===\n")
## fm3 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_p_contextfree_both +
##   (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_p_contextfree_both || Subject) +
##   (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_p_contextfree_both || Item)

## m3 <- lmer(fm3, data = dat)
## summary(m3)

## # ---- MODEL 4: context free both log ----
## cat("\n=== MODEL 4: Context Free Both Log (c_logp_contextfree_both) ===\n")
## fm4 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_logp_contextfree_both +
##   (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_logp_contextfree_both || Subject) +
##   (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_p_update + c_logp_contextfree_both || Item)

## m4 <- lmer(fm4, data = dat)
## summary(m4)
