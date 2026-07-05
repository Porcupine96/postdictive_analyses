import marimo

__generated_with = "0.15.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import marimo as mo
    import numpy as np
    import plotly.express as px
    import plotly.figure_factory as ff

    from scipy.stats import pearsonr, spearmanr
    return ff, mo, pd, px


@app.cell
def _():
    return


@app.cell
def _(pd):
    df = pd.read_csv("data/postdictive.csv")


    # df = df.join(cp_update, on="Item").reset_index(drop=True)
    # df["p_update_log"] = np.log(np.abs(df["p_update"]))

    df.head(5)
    return (df,)


@app.cell
def _():
    return


@app.cell
def _(df, ff, mo):
    labels = df["cond"].astype(str).dropna().unique().tolist()

    hist_data = [
        df.loc[df["cond"].astype(str) == label, "p_postdictive"].dropna().to_numpy()
        for label in labels
    ]

    label_map = {
        "0": "LoCP noun + pro-LoCP adj",
        "1": "HiCP noun + pro-LoCP adj",
        "2": "LoCP noun + pro-HiCP adj",
        "3": "HiCP noun + pro-HiCP adj",
    }

    cond_str = df["cond"].astype(str)

    hist_data = []
    legend_labels = []
    for code in ["0", "1", "2", "3"]:
        mask = cond_str == code
        if mask.any():
            hist_data.append(df.loc[mask, "p_postdictive"].dropna().to_numpy())
            legend_labels.append(label_map[code])

    mo.ui.plotly(ff.create_distplot(hist_data, group_labels=legend_labels, show_hist=False))
    return cond_str, label_map


@app.cell
def _(mo):
    use_log = mo.ui.radio(
        options=["no log", "log"], value="log", label="Use log?"
    )
    use_log
    return (use_log,)


@app.cell
def _(cond_str, df, label_map, mo, px, use_log):
    dd = df.assign(cond_label=cond_str.map(label_map).fillna(cond_str))
    desired_order = [label_map[c] for c in ["0", "1", "2", "3"] if (cond_str == c).any()]

    prefix = "" if use_log.value == "no log" else "_log"

    mo.ui.plotly(
        px.scatter(
            dd,
            x=f"{prefix}p_adj_given_ctx",
            y=f"{prefix}p_postdictive",
            color="cond_label",
            category_orders={"cond_label": desired_order},
            hover_data=["Item", "ItemExpID", "context", "adj", "noun", "cond", "cond_label", "typ"],
            title="P(adj | ctx) vs P(adj | n, ctx)",
            labels={
                "adj_given_ctx": "P(adj | ctx)",
                "postdictive": "P(adj | n, ctx)",
                "cond_label": "Condition",
            },
        )
    )
    return dd, desired_order


@app.cell
def _(dd, desired_order, df, pd):
    def p_adj_ctx_corr():
        per_cond = (
            dd.groupby("cond_label", sort=False)
               .apply(
                   lambda g: pd.Series({
                       "pearson_r": g[["p_adj_given_ctx", "p_postdictive"]]
                                      .corr(method="pearson").iloc[0, 1],
                       "n": len(g)
                   }),
                   include_groups=False
               )
               .reset_index()
        )

        overall = pd.DataFrame({
            "cond_label": ["Overall"],
            "pearson_r": [df[["p_adj_given_ctx", "p_postdictive"]]
                            .corr(method="pearson").iloc[0, 1]],
            "n": [len(df)]
        })

        out = pd.concat([overall, per_cond], ignore_index=True)
        out["cond_label"] = pd.Categorical(out["cond_label"],
                                           categories=["Overall"] + desired_order,
                                           ordered=True)
        return out.sort_values("cond_label").reset_index(drop=True)

    p_adj_ctx_corr()
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
