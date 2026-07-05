import argparse
import math

import pandas as pd


def compute_cpmi(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path)

    df["logp_cpmi"] = df["logp_n_given_ctx_adj"] - df["logp_denominator"]
    df["p_cpmi"] = df["logp_cpmi"].apply(lambda x: math.exp(x))

    df.to_csv(output_path, index=False)
    print(df.head())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Add CPMI = log P(n|ctx,adj) - log P(n|ctx) to a postdictive CSV."
    )
    parser.add_argument("--input", default="data/postdictive.csv")
    parser.add_argument("--output", default="data/postdictive_cpmi.csv")
    args = parser.parse_args()

    compute_cpmi(args.input, args.output)
