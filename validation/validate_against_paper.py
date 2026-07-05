# This is a sanity check to see the correlation between the probabilities calculated by GPT-2 (my custom script) and
# values that have already been in the dataset. The expectation is that they should be highly correlated (0.8 or more)
# but since I'm using a smaller model, it won't be perfect.

import pandas as pd

from scipy.stats import pearsonr

pd.set_option("display.max_columns", 10)
pd.set_option("display.width", 1000)


df = pd.read_csv("data/postdictive.csv")
df = df.rename(
    columns={"logp_adj_given_ctx": "my_logp_adj", "p_n_given_ctx_adj": "my_p_postadj"}
)


def get_cond(row):
    return {
        ("low", "low"): 0,
        ("low", "top"): 1,
        ("top", "low"): 2,
        ("top", "top"): 3,
    }[(row["adj_cond"], row["noun_cond"])]


noun_n400 = pd.read_csv("data/data noun n400.csv")
noun_n400["cond"] = noun_n400.apply(get_cond, axis=1)

columns = ["Item", "cond", "adj", "noun", "p_postadj", "gpt_logp_adj"]
paper_df = noun_n400.groupby(columns).size().reset_index()[columns]
paper_df = paper_df.rename(
    columns={"p_postadj": "paper_postadj", "gpt_logp_adj": "paper_logp_adj"}
)

print(f"len(df): {len(df)}")
print(f"len(paper_df): {len(paper_df)}")

merged = df.merge(paper_df, on=["Item", "cond", "adj", "noun"])

print(f"len(merged): {len(merged)}")
print("\n")
print(
    merged[
        [
            "Item",
            "cond",
            "adj",
            "noun",
            "my_logp_adj",
            "paper_logp_adj",
            "my_p_postadj",
            "paper_postadj",
        ]
    ].head()
)

print("\n\n")


# P(adj | ctx)
print(
    "Pearson correlation log_P(adj | ctx):",
    pearsonr(merged["my_logp_adj"], merged["paper_logp_adj"])[0],
)


# P(n | ctx + adj)
print(
    "Pearson correlation P(n | ctx + adj):",
    pearsonr(merged["my_p_postadj"], merged["paper_postadj"])[0],
)
