library(data.table)
library(ggplot2)
library(lme4)

# Load the same pre-aggregated windowed data you used for brms
dat <- fread("data/data noun n400.csv")

postdictive_dat <- fread("data/postdictive_cpmi.csv")
additional_dat <- fread("data/additional_predictors.csv")

dat <- merge(dat, postdictive_dat[, .(Item, noun, adj, logp_postdictive, logp_adj_given_ctx, logp_cpmi)], by = c("Item", "noun", "adj"), all.x = TRUE)
dat <- merge(dat, additional_dat, by = c("Item", "noun", "adj"), all.x = TRUE)

dat <- unique(dat, by = c("Item", "noun", "adj"))

dat[, p_update := p_postadj - p_preadj]
dat[, p_update_gpt := p_postadj_gpt - p_preadj_gpt]

# Pearson correlation between p_update and logp_cpmi
cor_result <- cor.test(dat$p_update, dat$logp_cpmi, method = "pearson")
print("\n")
print("==========")
print("Pearson correlation: p_update vs logp_cpmi")
print(cor_result)

# Scatter plot with regression line
dat[, condition := paste0("Noun: ", noun_cond, ", Adj: ", adj_cond)]

p <- ggplot(dat, aes(x = logp_cpmi, y = p_update, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_update and logp_cpmi",
    x = "logp_cpmi (log CPMI)",
    y = "p_update (probability update)",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_update_vs_cpmi.png", p, width = 10, height = 7, dpi = 300)

# Additional correlations
print("\n")
print("==========")
print("Pearson correlation: p_preadj vs p_preadj_gpt")
cor_preadj <- cor.test(dat$p_preadj, dat$p_preadj_gpt, method = "pearson")
print(cor_preadj)

p1 <- ggplot(dat, aes(x = p_preadj_gpt, y = p_preadj, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_preadj and p_preadj_gpt",
    x = "p_preadj_gpt",
    y = "p_preadj",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_preadj_vs_gpt.png", p1, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: p_postadj vs p_postadj_gpt")
cor_postadj <- cor.test(dat$p_postadj, dat$p_postadj_gpt, method = "pearson")
print(cor_postadj)

p2 <- ggplot(dat, aes(x = p_postadj_gpt, y = p_postadj, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_postadj and p_postadj_gpt",
    x = "p_postadj_gpt",
    y = "p_postadj",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_postadj_vs_gpt.png", p2, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: p_postadj_gpt vs p_contextfree_noun")
cor_contextfree_noun <- cor.test(dat$p_postadj_gpt, dat$p_contextfree_noun, method = "pearson")
print(cor_contextfree_noun)

p3 <- ggplot(dat, aes(x = p_contextfree_noun, y = p_postadj_gpt, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_postadj_gpt and p_contextfree_noun",
    x = "p_contextfree_noun",
    y = "p_postadj_gpt",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_postadj_gpt_vs_contextfree_noun.png", p3, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: p_postadj_gpt vs p_contextfree_both")
cor_contextfree_both <- cor.test(dat$p_postadj_gpt, dat$p_contextfree_both, method = "pearson")
print(cor_contextfree_both)

p4 <- ggplot(dat, aes(x = p_contextfree_both, y = p_postadj_gpt, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_postadj_gpt and p_contextfree_both",
    x = "p_contextfree_both",
    y = "p_postadj_gpt",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_postadj_gpt_vs_contextfree_both.png", p4, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: logp_postadj_gpt vs logp_contextfree_noun")
cor_logp_contextfree_noun <- cor.test(dat$logp_postadj_gpt, dat$logp_contextfree_noun, method = "pearson")
print(cor_logp_contextfree_noun)

p5 <- ggplot(dat, aes(x = logp_contextfree_noun, y = logp_postadj_gpt, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between logp_postadj_gpt and logp_contextfree_noun",
    x = "logp_contextfree_noun",
    y = "logp_postadj_gpt",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/logp_postadj_gpt_vs_contextfree_noun.png", p5, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: logp_postadj_gpt vs logp_contextfree_both")
cor_logp_contextfree_both <- cor.test(dat$logp_postadj_gpt, dat$logp_contextfree_both, method = "pearson")
print(cor_logp_contextfree_both)

p6 <- ggplot(dat, aes(x = logp_contextfree_both, y = logp_postadj_gpt, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between logp_postadj_gpt and logp_contextfree_both",
    x = "logp_contextfree_both",
    y = "logp_postadj_gpt",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/logp_postadj_gpt_vs_contextfree_both.png", p6, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: p_update vs p_update_gpt")
cor_update_gpt <- cor.test(dat$p_update, dat$p_update_gpt, method = "pearson")
print(cor_update_gpt)

p7 <- ggplot(dat, aes(x = p_update_gpt, y = p_update, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_update and p_update_gpt",
    x = "p_update_gpt",
    y = "p_update",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_update_vs_update_gpt.png", p7, width = 10, height = 7, dpi = 300)

print("\n")
print("==========")
print("Pearson correlation: p_update_gpt vs logp_cpmi")
cor_update_gpt_cpmi <- cor.test(dat$p_update_gpt, dat$logp_cpmi, method = "pearson")
print(cor_update_gpt_cpmi)

p8 <- ggplot(dat, aes(x = logp_cpmi, y = p_update_gpt, color = condition)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Relationship between p_update_gpt and logp_cpmi",
    x = "logp_cpmi (log CPMI)",
    y = "p_update_gpt",
    color = "Condition"
  ) +
  theme_bw() +
  theme(legend.position = "bottom")

ggsave("figures/p_update_gpt_vs_cpmi.png", p8, width = 10, height = 7, dpi = 300)
