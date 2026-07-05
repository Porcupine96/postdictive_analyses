import pandas as pd
from adjective_info import check_adjective

def filter_adjectives(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path)
    df_adj = df[df['word'].apply(check_adjective)]
    df_adj.to_csv(output_path, index=False)

if __name__ == "__main__":
    filter_adjectives(
        "data/most_probable_after_ctx.csv",
        "data/most_probable_after_ctx_adj_only.csv"
    )
