library(data.table)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400.csv")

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


dat[, gpt_p_adj := exp(gpt_logp_adj)]
dat[, c_gpt_p_adj := gpt_p_adj - mean(gpt_p_adj, na.rm=TRUE)]

# log
dat[, c_gpt_logp_adj := gpt_logp_adj - mean(gpt_logp_adj, na.rm=TRUE)]

# ---- MODEL ----
fm <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_gpt_logp_adj +
          (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_gpt_logp_adj || Subject) +
          (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_gpt_logp_adj || Item)

model1 <- lmer(fm, data = dat)

summary(model1)
