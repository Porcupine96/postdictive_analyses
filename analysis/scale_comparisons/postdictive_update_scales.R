# Reproduction of the model from the article

library(data.table)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400.csv")
# postdictive_dat <- fread("data/postdictive.csv")
postdictive_dat <- fread("data/postdictive_adj_only.csv")

EPS = 1e-10
dat[, p_postadj := p_postadj + EPS]
dat[, p_preadj := p_preadj + EPS]

# dat <- merge(dat, unique(postdictive_dat[, .(Item, p_postdictive, logp_postdictive)], by = "Item") , by = "Item", all.x = TRUE)

dat <- merge(dat, unique(postdictive_dat[, .(Item, noun, adj, p_postdictive, logp_postdictive)], by = c("Item", "noun", "adj")) , by = c("Item", "noun", "adj"), all.x = TRUE)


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
if (!"c_postdictive_linear" %in% names(dat))    dat[, c_postdictive_linear := as.numeric(scale(p_postdictive, scale = FALSE))]
if (!"c_postdictive_log" %in% names(dat))    dat[, c_postdictive_log := as.numeric(scale(logp_postdictive, scale = FALSE))]

# CP update as difference of log-probabilities

if (!"p_update" %in% names(dat)) dat[, p_update := p_postadj - p_preadj]
if (!"p_update_log" %in% names(dat)) dat[, p_update_log := log(p_postadj) - log(p_preadj)]

# Create linear and logarithmic versions of both variables (centered, not scaled)
dat[, c_p_preadj_linear := p_preadj - mean(p_preadj, na.rm=TRUE)]
dat[, c_p_preadj_log := log(p_preadj) - mean(log(p_preadj), na.rm=TRUE)]
dat[, c_p_update_linear := p_update - mean(p_update, na.rm=TRUE)]
dat[, c_p_update_log := p_update_log - mean(p_update_log, na.rm=TRUE)]

# Model 1: p_preadj linear & p_update linear
cat("\n=== Model 1: p_preadj linear & p_update linear ===\n")
fm1 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_update_linear + c_postdictive_linear +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_update_linear + c_postdictive_linear || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_update_linear + c_postdictive_linear || Item)
model1 <- lmer(fm1, data = dat)
summary(model1)

# Model 2: p_preadj linear & p_update logarithm
cat("\n=== Model 2: p_preadj linear & p_update logarithm ===\n")
fm2 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_update_log + c_postdictive_linear +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_update_log + c_postdictive_linear || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_update_log + c_postdictive_linear || Item)
model2 <- lmer(fm2, data = dat)
summary(model2)

# Model 3: p_preadj logarithm & p_update linear
cat("\n=== Model 3: p_preadj logarithm & p_update linear ===\n")
fm3 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_log + c_p_update_linear + c_postdictive_linear +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_log + c_p_update_linear + c_postdictive_linear || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_log + c_p_update_linear + c_postdictive_linear || Item)
model3 <- lmer(fm3, data = dat)
summary(model3)

# Model 4: p_preadj logarithm & p_update logarithm
cat("\n=== Model 4: p_preadj logarithm & p_update logarithm ===\n")
fm4 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_log + c_p_update_log + c_postdictive_linear +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_log + c_p_update_log + c_postdictive_linear || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_log + c_p_update_log + c_postdictive_linear || Item)
model4 <- lmer(fm4, data = dat)
summary(model4)

# Model 5: Both linear and logarithmic versions of both variables
cat("\n=== Model 5: Both linear and logarithmic versions of both variables ===\n")
fm5 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq +
  c_p_preadj_linear + c_p_preadj_log + c_p_update_linear + c_p_update_log + c_postdictive_linear + c_postdictive_log +
  (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_preadj_log + c_p_update_linear + c_p_update_log + c_postdictive_linear + c_postdictive_log || Subject) +
  (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj_linear + c_p_preadj_log + c_p_update_linear + c_p_update_log + c_postdictive_linear + c_postdictive_log || Item)
model5 <- lmer(fm5, data = dat)
summary(model5)
