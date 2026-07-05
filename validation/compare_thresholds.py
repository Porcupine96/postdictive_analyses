import pandas as pd
from scipy.stats import pearsonr

def main():
    # old_file = "data/postdictive_adj_only.csv"
    # new_file = "data/postdictive.csv"

    old_file = "data/postdictive_cpmi_adj_only.csv"
    new_file = "data/postdictive_cpmi.csv"
    
    df_old = pd.read_csv(old_file)
    df_new = pd.read_csv(new_file)
    
    columns_to_correlate = [
        "p_adj_given_ctx",
        "logp_adj_given_ctx",
        "p_n_given_ctx_adj",
        "logp_n_given_ctx_adj",
        "p_nominator",
        "logp_nominator",
        "p_denominator",
        "logp_denominator",
        "p_postdictive",
        "logp_postdictive"
    ]
    
    print("Pearson Correlations between old and new files:")
    print("=" * 60)
    
    for column in columns_to_correlate:
        if column in df_old.columns and column in df_new.columns:
            old_values = df_old[column].dropna()
            new_values = df_new[column].dropna()
            
            min_length = min(len(old_values), len(new_values))
            old_values = old_values.iloc[:min_length]
            new_values = new_values.iloc[:min_length]
            
            correlation, p_value = pearsonr(old_values, new_values)
            
            print(f"{column:30s}: r = {correlation:.6f}, p = {p_value:.4e}")
        else:
            print(f"{column:30s}: Column not found in one or both files")
    
    print("=" * 60)

if __name__ == "__main__":
    main()

