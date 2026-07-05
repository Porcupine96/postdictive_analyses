library(data.table)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400.csv")
postdictive_dat <- fread("data/postdictive_cpmi.csv")

dat <- merge(dat, postdictive_dat[, .(Item, noun, adj, logp_postdictive, logp_adj_given_ctx, logp_cpmi)], by = c("Item", "noun", "adj"), all.x = TRUE)

EPS = 1e-10
dat[, p_postadj := p_postadj + EPS]
dat[, p_preadj := p_preadj + EPS]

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
if (!"c_logp_preadj" %in% names(dat))    dat[, c_logp_preadj := as.numeric(scale(log(p_preadj), scale = FALSE))]
if (!"c_logp_adj" %in% names(dat))       dat[, c_logp_adj := as.numeric(scale(gpt_logp_adj, scale = FALSE))]
if (!"c_p_adj" %in% names(dat))          dat[, c_p_adj := as.numeric(scale(exp(gpt_logp_adj), scale = FALSE))]
if (!"c_p_update" %in% names(dat))       dat[, c_p_update := as.numeric(scale(p_postadj - p_preadj, scale = FALSE))]
if (!"c_logp_update" %in% names(dat))    dat[, c_logp_update := as.numeric(scale(log(p_postadj) - log(p_preadj), scale = FALSE))]
if (!"c_logp_cpmi" %in% names(dat))      dat[, c_logp_cpmi := as.numeric(scale(logp_cpmi, scale = FALSE))]

## if (!"c_logp_cpmi2" %in% names(dat))     dat[, c_logp_cpmi2 := as.numeric(scale(logp_postdictive - logp_adj_given_ctx, scale = FALSE))]


# ---- MODEL ----
fm1 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_logp_preadj +              c_logp_update + c_logp_cpmi +
           (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_logp_preadj + c_p_update + c_logp_update + c_logp_cpmi || Subject) +
           (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_logp_preadj + c_p_update + c_logp_update + c_logp_cpmi || Item)

fm2 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj +                              c_logp_update + c_logp_cpmi +
           (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_p_preadj + c_logp_preadj + c_p_update + c_logp_update + c_logp_cpmi || Subject) +
           (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_p_preadj + c_logp_preadj + c_p_update + c_logp_update + c_logp_cpmi || Item)


fm1 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_logp_cpmi + c_p_preadj + c_p_update +
           (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_logp_cpmi + c_p_preadj + c_p_update + c_logp_update || Subject) +
           (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_logp_cpmi + c_p_preadj + c_p_update + c_logp_update || Item)

fm2 <- uV ~ c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_logp_cpmi + c_p_preadj + c_p_update + c_logp_update + 
           (c_preadj_bline + c_prenoun_bline + s_ctx_n_words + s_concr + s_pld20 + s_logfreq + c_logp_cpmi + c_p_preadj + c_p_update + c_logp_update || Subject) +
           (c_preadj_bline + c_prenoun_bline +                 s_concr + s_pld20 + s_logfreq + c_logp_cpmi + c_p_preadj + c_p_update + c_logp_update || Item)


model1 <- lmer(fm1, data = dat, REML = FALSE)
model2 <- lmer(fm2, data = dat, REML = FALSE)

print(summary(model1))
print("\n")
print("===================================")
print("\n")
print(summary(model2))
print("\n")
print("==========")
print("\n")
print(anova(model1, model2))


cat("Finished!\n")
