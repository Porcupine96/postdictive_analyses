import pandas as pd
import numpy as np
from scipy.spatial.distance import cosine
import gensim.downloader as api


def load_glove_model():
    """Load pretrained GloVe embeddings."""
    print("Loading GloVe model (this may take a few minutes on first run)...")
    model = api.load("glove-wiki-gigaword-100")
    print("GloVe model loaded successfully")
    return model


def get_embedding(word, model):
    """Get GloVe embedding for a word."""
    try:
        return model[word.lower()]
    except KeyError:
        return None


def calculate_cosine_distance(vec1, vec2):
    """Calculate cosine distance between two vectors."""
    if vec1 is None or vec2 is None:
        return np.nan
    return cosine(vec1, vec2)


def main():
    input_file = "data/data noun n400.csv"
    output_file = "data/data noun n400_glove.csv"

    print(f"Reading {input_file}...")
    df = pd.read_csv(input_file)

    print(f"Total rows: {len(df)}")

    model = load_glove_model()

    unique_pairs = df[['adj', 'noun']].drop_duplicates()
    print(f"Found {len(unique_pairs)} unique (adj, noun) pairs")

    pair_distances = {}

    print("Calculating cosine distances...")
    for idx, (_, row) in enumerate(unique_pairs.iterrows()):
        adj = row['adj']
        noun = row['noun']

        if idx % 100 == 0:
            print(f"Processing pair {idx + 1}/{len(unique_pairs)}")

        adj_vec = get_embedding(adj, model)
        noun_vec = get_embedding(noun, model)

        distance = calculate_cosine_distance(adj_vec, noun_vec)
        pair_distances[(adj, noun)] = distance

    print("Adding glove_dist column to dataframe...")
    df['glove_dist'] = df.apply(lambda row: pair_distances[(row['adj'], row['noun'])], axis=1)

    missing_embeddings = df['glove_dist'].isna().sum()
    if missing_embeddings > 0:
        print(f"Warning: {missing_embeddings} rows have missing GloVe embeddings")

    print(f"Saving results to {output_file}...")
    df.to_csv(output_file, index=False)

    print("Done!")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    main()
