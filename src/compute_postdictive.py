import copy
import torch
import math
import numpy as np
import pandas as pd
import gc

from time import time
from tqdm import tqdm
from collections import defaultdict, deque
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from wordfreq import top_n_list
from typing import List


# MODEL = "gpt2"
# BATCH_SIZE = 2000

MODEL = "gpt2-xl"
BATCH_SIZE = 256
DICTIONARY = top_n_list("en", 500_000)

READ_MOST_PROBABLE = True


T = 1e-6
# T = 1e-5

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"


print("Using device:", device)


model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL)

vocab_size = model.config.vocab_size
tokenized_dict = { tuple(tokenizer(" " + w, add_special_tokens=False).input_ids) for w in DICTIONARY }


def build_trie(tokenized_dict):
    children = defaultdict(set)
    terminal = set()
    for seq in tokenized_dict:
        # add edges for all proper prefixes
        for i in range(len(seq) - 1):
            children[seq[:i+1]].add(seq[i+1])
        # mark the full word as terminal
        terminal.add(seq)
    return children, terminal

trie_children, trie_terminal = build_trie(tokenized_dict)


def is_boundary(tid):
    s = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
    if not s:
        return True
    c = s[0]
    return not (c.isalpha() or c in "-'’")

def starts_with_space(tid):
    s = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
    return len(s) >= 2 and s[0] == " " and s[1].isalpha()

starts_with_space_mask = torch.tensor([starts_with_space(i) for i in range(vocab_size)],
                                      dtype=torch.bool, device=device)
boundary_mask = torch.tensor([is_boundary(i) for i in range(vocab_size)],
                             dtype=torch.bool, device=device)

BOUNDARY_IDX = boundary_mask.nonzero(as_tuple=False).squeeze(-1)


def tokens_to_word(token_ids, clean: bool = False):
    text = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
    if clean:
        return text.lstrip()
    return text


def stack_past_key_values(past_key_values_list, target_device):
    if not past_key_values_list:
        return None
    
    num_layers = len(past_key_values_list[0])
    stacked = []
    
    for layer_idx in range(num_layers):
        # Keep caches on target device; this is a no-op if already there
        keys = torch.cat([pkv[layer_idx][0].to(target_device) for pkv in past_key_values_list], dim=0)
        values = torch.cat([pkv[layer_idx][1].to(target_device) for pkv in past_key_values_list], dim=0)
        stacked.append((keys, values))
    
    return DynamicCache.from_legacy_cache(tuple(stacked))


def slice_cache_device(past: DynamicCache, i: int) -> DynamicCache:
    new_cache = DynamicCache()
    for layer_idx in range(len(past)):
        k = past[layer_idx][0][i:i+1].cpu()  # [1, heads, seq, dim]
        v = past[layer_idx][1][i:i+1].cpu()  # [1, heads, seq, dim]
        new_cache.update(k, v, layer_idx)
    return new_cache


@torch.inference_mode()
def most_probable(context: str):
    log_T = math.log(T)

    enc = tokenizer(context, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)

    total_start = time()

    init_cache = DynamicCache(config=model.config)
    out0 = model(input_ids=input_ids, past_key_values=init_cache, use_cache=True)
    past0 = out0.past_key_values
    log_probs0 = torch.log_softmax(out0.logits[:, -1, :], dim=-1).squeeze(0)

    words = defaultdict(float)

    # first tokens must begin with a space + letter (heuristic)
    space_tokens = torch.arange(vocab_size, device=device)[starts_with_space_mask]
    space_log_probs = log_probs0[starts_with_space_mask]
    
    candidates = []
    for token_id, log_prob in zip(space_tokens.tolist(), space_log_probs.tolist()):
        prefix = (token_id,)
        if log_prob >= log_T and (prefix in trie_children or prefix in trie_terminal):
            candidates.append({
                'tokens': [token_id],
                'log_prob': log_prob,
                'past_key_values': past0
            })
    
    max_length = 10
    
    for length in range(1, max_length + 1):
        if not candidates:
            break
        
        current_length_candidates = [c for c in candidates if len(c['tokens']) == length]
        candidates = [c for c in candidates if len(c['tokens']) != length]

        if not current_length_candidates:
            continue
        
        num_batches = (len(current_length_candidates) + BATCH_SIZE - 1) // BATCH_SIZE
        
        for batch_idx in range(num_batches):
            batch_start = batch_idx * BATCH_SIZE
            batch_end = min(batch_start + BATCH_SIZE, len(current_length_candidates))
            batch_candidates = current_length_candidates[batch_start:batch_end]
            
            batch_tokens = torch.tensor([[c['tokens'][-1]] for c in batch_candidates], device=device)
            batch_past_key_values = stack_past_key_values([c['past_key_values'] for c in batch_candidates], device)
            
            out = model(input_ids=batch_tokens, past_key_values=batch_past_key_values, use_cache=True)
            log_probs_next = torch.log_softmax(out.logits[:, -1, :], dim=-1)  # [B, V]

            boundary_mass = torch.logsumexp(log_probs_next[:, BOUNDARY_IDX], dim=1)  # [B]
            
            # Record words ONLY if current token sequence is a terminal word
            for i, candidate in enumerate(batch_candidates):
                if tuple(candidate['tokens']) in trie_terminal:
                    word_text = tokens_to_word(candidate['tokens'], clean=True)
                    word_log_prob = candidate['log_prob'] + boundary_mass[i].item()
                    
                    if word_log_prob >= log_T:
                        if word_text in words:
                            words[word_text] = torch.logsumexp(
                                torch.tensor([words[word_text], word_log_prob]),
                                dim=0
                            ).item()
                        else:
                            words[word_text] = word_log_prob

            # Expand only along dictionary-allowed children; **threshold gating** (exact for T)
            for i, candidate in enumerate(batch_candidates):
                current_log_prob = candidate['log_prob']
                allowed = trie_children.get(tuple(candidate['tokens']), ())
                if not allowed:
                    continue

                allowed_list = list(allowed)
                allowed_tensor = torch.tensor(allowed_list, device=device)
                allowed_log_probs = log_probs_next[i, allowed_tensor]  # [A]

                if allowed_log_probs.numel() == 0:
                    continue

                # Replace fixed top-k with threshold gating
                cut = log_T - current_log_prob  # minimal next-step log prob to keep >= T overall
                mask = allowed_log_probs >= cut
                if not mask.any():
                    continue

                next_ids = allowed_tensor[mask].tolist()
                next_log_probs = allowed_log_probs[mask].tolist()

                past_for_next = slice_cache_device(out.past_key_values, i)

                for next_token_id, next_log_prob in zip(next_ids, next_log_probs):
                    combined_log_prob = current_log_prob + next_log_prob
                    if combined_log_prob < log_T:
                        continue  # guard (should rarely trigger)

                    new_tokens = candidate['tokens'] + [next_token_id]

                    candidates.append({
                        'tokens': new_tokens,
                        'log_prob': combined_log_prob,
                        'past_key_values': past_for_next
                    })
            
            del batch_past_key_values
            del out
            del log_probs_next
            del boundary_mass
            
        for candidate in current_length_candidates:
            del candidate['past_key_values']
        del current_length_candidates
        
        if device == "cuda":
            torch.cuda.empty_cache()

    total_end = time()
    print(f"Total time: {total_end - total_start:0.3f} sec")

    return [(w, math.exp(p)) for w, p in sorted(words.items(), key=lambda x: x[1], reverse=True)]



@torch.inference_mode()
def score(contexts: List[str], endings: List[str]):
    """
    Compute P(ending | context) for pairs of (context, ending), where `ending` is a single word.
    Consistent with `most_probable`: the probability includes the mass of a following boundary token.

    Args:
        contexts: list of context strings
        endings: list of single-word strings (no leading space needed)

    Returns:
        A list of dicts with keys: context, ending, prob, log_prob (in the same order as inputs).
    """
    if len(contexts) != len(endings):
        raise ValueError("`contexts` and `endings` must have the same length")

    n = len(contexts)
    results = [None] * n

    # Pre-tokenize endings as `" " + ending` to match most_probable
    endings_tokens = [tokenizer(" " + e, add_special_tokens=False).input_ids for e in endings]

    # Map each unique context to the indices where it appears
    ctx_to_indices = defaultdict(list)
    for i, ctx in enumerate(contexts):
        ctx_to_indices[ctx].append(i)

    # Cache for contexts: past and initial next-token logprobs
    context_cache = {}

    for ctx, idxs in ctx_to_indices.items():
        # Build / reuse past and next-token distribution for this context
        if ctx in context_cache:
            past0, log_probs0 = context_cache[ctx]
        else:
            enc = tokenizer(ctx, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            init_cache = DynamicCache(config=model.config)
            out0 = model(input_ids=input_ids, past_key_values=init_cache, use_cache=True)
            past0 = out0.past_key_values
            log_probs0 = torch.log_softmax(out0.logits[:, -1, :], dim=-1).squeeze(0)  # [V]
            context_cache[ctx] = (past0, log_probs0)

        # Group pairs by the (ending) token length to avoid padding
        len_groups = defaultdict(list)
        for i in idxs:
            L = len(endings_tokens[i])
            if L == 0:
                # Degenerate case: no tokens for " " + ending -> prob 0
                results[i] = {
                    "context": contexts[i],
                    "ending": endings[i],
                    "prob": 0.0,
                    "log_prob": float("-inf"),
                }
            else:
                len_groups[L].append(i)

        # For each length group, process in micro-batches
        for L, group in len_groups.items():
            if not group:
                continue

            for start in range(0, len(group), BATCH_SIZE):
                batch_indices = group[start:start + BATCH_SIZE]
                B = len(batch_indices)

                # [B, L] ending token ids
                batch_tokens_list = [endings_tokens[i] for i in batch_indices]
                # Ensure all have the same length
                assert all(len(toks) == L for toks in batch_tokens_list)

                batch_tokens = torch.tensor(batch_tokens_list, device=device, dtype=torch.long)  # [B, L]

                # Tile the context cache across the batch (kept on device; no CPU round-trip)
                batch_cache = stack_past_key_values([past0] * B, device)

                # Run the full ending sequence in one forward pass
                out = model(input_ids=batch_tokens, past_key_values=batch_cache, use_cache=True)
                logits = out.logits  # [B, L, V]

                # Log prob for first token comes from the context distribution
                t0_ids = batch_tokens[:, 0]  # [B]
                t0_logp = log_probs0[t0_ids]  # [B]

                # Additional token logprobs (positions 1..L-1) come from logits after positions 0..L-2
                add_logp = torch.zeros(B, device=device)
                if L > 1:
                    for pos in range(L - 1):
                        # logits[:, pos, :] predicts the token at pos+1
                        lp_pos = torch.log_softmax(logits[:, pos, :], dim=-1)  # [B, V]
                        next_ids = batch_tokens[:, pos + 1]  # [B]
                        add_logp += lp_pos.gather(1, next_ids.unsqueeze(1)).squeeze(1)  # [B]

                # Boundary mass from the distribution AFTER the last token
                lp_last = torch.log_softmax(logits[:, L - 1, :], dim=-1)  # [B, V]
                boundary_mass = torch.logsumexp(lp_last[:, BOUNDARY_IDX], dim=1)  # [B]

                total_logp = t0_logp + add_logp + boundary_mass  # [B]

                # Write out results in original order
                for j, idx in enumerate(batch_indices):
                    lp = float(total_logp[j].item())
                    results[idx] = {
                        "context": contexts[idx],
                        "ending": endings[idx],
                        "prob": math.exp(lp),
                        "log_prob": lp,
                    }

                # Cleanup
                del batch_tokens, batch_cache, out, logits, t0_ids, t0_logp, add_logp, lp_last, boundary_mass, total_logp
                if device == "cuda":
                    torch.cuda.empty_cache()

    return results



# mp = most_probable("He was so busy and overwhelmed that he had forgotten to respond to the")

# print(f"Found {len(mp)} words")
# for w, p in mp[:10]:
#     print(f"{p:0.6f} -- '{w}'")


# print("done")

# sample = [w for w, p in mp[:10]]
# contexts = ["He was so busy and overwhelmed that he had forgotten to respond to the"] * len(sample)

# start_time = time()

# results = score(contexts, sample)

# for r in results:
#     print(f"{r['prob']:0.6f} -- '{r['ending']}'")

# end_time = time()
# print(f"Time: {end_time - start_time:0.3f} sec")
# print("done")


# Assumes `most_probable` and `score` from the updated script are already defined in scope.

def _logsumexp_list(xs):
    """Numerically stable logsumexp over a python list of floats."""
    if not xs:
        return float("-inf")
    m = max(xs)
    if m == float("-inf"):
        return float("-inf")
    s = sum(math.exp(x - m) for x in xs)
    return m + math.log(s)


# --- Load dataset -------------------------------------------------------------

df = pd.read_csv("data/dataset.csv")

# Map each Item to its (unique) context
contexts = {}
for _, row in df.iterrows():
    contexts[row["Item"]] = row["context"]


# --- Stage 1: most probable words after each context --------------------------

print("Calculating most probable words after each context...")

most_probable_after_ctx_rows = []

if READ_MOST_PROBABLE:
    print("Reading most probable words after each context from data/most_probable_after_ctx.csv ...")
    most_probable_after_ctx_df = pd.read_csv("data/most_probable_after_ctx.csv")
    # Ensure columns are as expected; convert to list-of-dicts to match downstream usage
    expected_cols = {"Item", "context", "word", "p", "log_p"}
    missing = expected_cols - set(most_probable_after_ctx_df.columns)
    if missing:
        raise ValueError(f"most_probable_after_ctx.csv is missing columns: {missing}")
    most_probable_after_ctx_rows = most_probable_after_ctx_df.to_dict("records")
else:
    print("Calculating most probable words after each context...")

    for item, ctx in tqdm(contexts.items()):
        # Updated: new most_probable does not take T as an argument (uses global T)
        most_probable_after_ctx = most_probable(ctx)

        for w, p in most_probable_after_ctx:
            most_probable_after_ctx_rows.append(
                {
                    "Item": item,
                    "context": ctx,
                    "word": w,
                    "p": p,
                    "log_p": math.log(p),
                }
            )

    most_probable_after_ctx_df = pd.DataFrame(most_probable_after_ctx_rows)
    most_probable_after_ctx_df.to_csv("data/most_probable_after_ctx.csv", index=False)

# For denominator computations later
item_to_most_probable = defaultdict(list)
for row in most_probable_after_ctx_rows:
    item_to_most_probable[row["Item"]].append((row["word"], row["p"], row["log_p"]))


# --- Stage 2: postdictive probabilities --------------------------------------

print("Calculating postdictive probabilities...")

# Prepare batch inputs for the three main pieces:
#  A) P(adj | ctx)
#  B) P(noun | ctx + ' ' + adj)
#  C) P(adj noun | ctx)  <-- phrase probability with boundary after noun
contexts_list = df["context"].tolist()
adjs_list = df["adj"].tolist()
nouns_list = df["noun"].tolist()

# A) Score adjectives given their contexts (batched)
score_adj = score(contexts_list, adjs_list)
p_adj_given_ctx = [r["prob"] for r in score_adj]
logp_adj_given_ctx = [r["log_prob"] for r in score_adj]

# B) Score noun given (context + ' ' + adj) (batched)
contexts_plus_adj = [f"{c} {a}" for c, a in zip(contexts_list, adjs_list)]
score_n_given_ctx_adj = score(contexts_plus_adj, nouns_list)
p_n_given_ctx_adj = [r["prob"] for r in score_n_given_ctx_adj]
logp_n_given_ctx_adj = [r["log_prob"] for r in score_n_given_ctx_adj]

# C) Numerator as phrase probability directly: P(adj noun | ctx) (batched)
phrase_adj_noun = [f"{a} {n}" for a, n in zip(adjs_list, nouns_list)]
score_phrase = score(contexts_list, phrase_adj_noun)
p_nominator = [r["prob"] for r in score_phrase]
logp_nominator = [r["log_prob"] for r in score_phrase]

# Denominator: sum_x P(x noun | ctx), where x ranges over the most-probable words (per Item)
# We'll batch efficiently by grouping all requests per unique context to reuse its cache inside `score`.
denom_logps_per_row = [[] for _ in range(len(df))]  # collect log-probs per row, then logsumexp

# Build: context -> list of (ending_phrase, row_index)
denom_groups = defaultdict(list)
for idx, row in df.iterrows():
    item = row["Item"]
    ctx = row["context"]
    noun = row["noun"]
    # For each candidate x after this context, we need P(f"{x} {noun}" | ctx)
    for x, _, _ in item_to_most_probable[item]:
        denom_groups[ctx].append((f"{x} {noun}", idx))

# For each context, score all needed phrases in one or a few calls
print("Scoring denominators (batched per context)...")
for ctx, pairs in tqdm(denom_groups.items()):
    if not pairs:
        continue

    # Deduplicate phrases within this context to avoid redundant scoring
    phrase_to_rows = defaultdict(list)
    for phrase, ridx in pairs:
        phrase_to_rows[phrase].append(ridx)

    endings_batch = list(phrase_to_rows.keys())
    contexts_batch = [ctx] * len(endings_batch)

    # One batched call per context
    scored = score(contexts_batch, endings_batch)

    # Distribute results to all rows that requested the same phrase
    for res in scored:
        lp = res["log_prob"]
        for ridx in phrase_to_rows[res["ending"]]:
            denom_logps_per_row[ridx].append(lp)

# Now compute denominators and final postdictive values
postdictive_rows = []
for i, row in enumerate(df.itertuples(index=False)):
    # Convert namedtuple fields to dict-like access
    item = getattr(row, "Item")
    itemexpid = getattr(row, "ItemExpID")
    ctx = getattr(row, "context")
    adj = getattr(row, "adj")
    noun = getattr(row, "noun")
    cond = getattr(row, "cond")
    typ = getattr(row, "typ")

    lp_adj_ctx = logp_adj_given_ctx[i]
    p_adj_ctx = p_adj_given_ctx[i]

    lp_n_ctx_adj = logp_n_given_ctx_adj[i]
    p_n_ctx_adj = p_n_given_ctx_adj[i]

    # Numerator from phrase score
    lp_num = logp_nominator[i]
    p_num = p_nominator[i]

    # Denominator: logsumexp over all x for this row
    lp_den = _logsumexp_list(denom_logps_per_row[i])
    p_den = 0.0 if lp_den == float("-inf") else math.exp(lp_den)

    # Postdictive
    lp_post = lp_num - lp_den
    p_post = math.exp(lp_post) if lp_den != float("-inf") else 0.0

    postdictive_rows.append(
        {
            "Item": item,
            "ItemExpID": itemexpid,
            "context": ctx,
            "adj": adj,
            "noun": noun,
            "cond": cond,
            "typ": typ,
            "p_adj_given_ctx": p_adj_ctx,
            "logp_adj_given_ctx": lp_adj_ctx,
            "p_n_given_ctx_adj": p_n_ctx_adj,
            "logp_n_given_ctx_adj": lp_n_ctx_adj,
            "p_nominator": p_num,
            "logp_nominator": lp_num,
            "p_denominator": p_den,
            "logp_denominator": lp_den,
            "p_postdictive": p_post,
            "logp_postdictive": lp_post,
        }
    )

postdictive_df = pd.DataFrame(postdictive_rows)
postdictive_df.to_csv("data/postdictive.csv", index=False)
