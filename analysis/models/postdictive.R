library(data.table)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400.csv")
postdictive_dat <- fread("data/postdictive.csv")
additional_dat <- fread("data/additional_predictors.csv")
#postdictive_dat <- fread("data/postdictive_adj_only.csv")

# EPS = 1e-10
# dat[, p_postadj := p_postadj + EPS]
# dat[, p_preadj := p_preadj + EPS]

dat <- merge(dat, postdictive_dat[, .(Item, noun, adj, logp_postdictive, logp_adj_given_ctx)], by = c("Item", "noun", "adj"), all.x = TRUE)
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
if (!"c_preadj_bline" %in% names(dat))       dat[, c_preadj_bline := preadj_bline - mean(preadj_bline, na.rm=TRUE)]
if (!"c_prenoun_bline" %in% names(dat))      dat[, c_prenoun_bline := prenoun_bline - mean(prenoun_bline, na.rm=TRUE)]
if (!"c_p_preadj" %in% names(dat))           dat[, c_p_preadj := as.numeric(scale(p_preadj, scale = FALSE))]
if (!"c_logp_postdictive" %in% names(dat))   dat[, c_logp_postdictive := as.numeric(scale(logp_postdictive, scale = FALSE))]
if (!"c_p_preadj_gpt" %in% names(dat))       dat[, c_p_preadj_gpt := as.numeric(scale(p_preadj_gpt, scale = FALSE))]

if (!"c_p_update" %in% names(dat))       dat[, c_p_update := as.numeric(scale(p_postadj - p_preadj, scale = FALSE))]
if (!"c_p_update_gpt" %in% names(dat))   dat[, c_p_update_gpt := as.numeric(scale(p_postadj_gpt - p_preadj_gpt, scale = FALSE))]

# ---- MODEL ----
fm <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_gpt + c_logp_postdictive +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_gpt + c_logp_postdictive || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_gpt + c_logp_postdictive || Item)

model1 <- lmer(
  fm
  ,
  data   = dat,
)

summary(model1)
