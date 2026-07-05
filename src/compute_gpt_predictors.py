import torch
import math
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from typing import List


MODEL = "gpt2-xl"
BATCH_SIZE = 256

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"

print("Using device:", device)

model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL)

vocab_size = model.config.vocab_size


def is_boundary(tid):
    s = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
    if not s:
        return True
    c = s[0]
    return not (c.isalpha() or c in "-''")


boundary_mask = torch.tensor([is_boundary(i) for i in range(vocab_size)],
                             dtype=torch.bool, device=device)

BOUNDARY_IDX = boundary_mask.nonzero(as_tuple=False).squeeze(-1)


def stack_past_key_values(past_key_values_list, target_device):
    if not past_key_values_list:
        return None

    num_layers = len(past_key_values_list[0])
    stacked = []

    for layer_idx in range(num_layers):
        keys = torch.cat([pkv[layer_idx][0].to(target_device) for pkv in past_key_values_list], dim=0)
        values = torch.cat([pkv[layer_idx][1].to(target_device) for pkv in past_key_values_list], dim=0)
        stacked.append((keys, values))

    return DynamicCache.from_legacy_cache(tuple(stacked))


@torch.inference_mode()
def score(contexts: List[str], endings: List[str]):
    """
    Compute P(ending | context) for pairs of (context, ending), where `ending` can be one or more words.
    The probability includes the mass of a following boundary token.

    Args:
        contexts: list of context strings
        endings: list of ending strings (one or more words, no leading space needed)

    Returns:
        A list of dicts with keys: context, ending, prob, log_prob (in the same order as inputs).
    """
    if len(contexts) != len(endings):
        raise ValueError("`contexts` and `endings` must have the same length")

    n = len(contexts)
    results = [None] * n

    endings_tokens = [tokenizer(" " + e, add_special_tokens=False).input_ids for e in endings]

    ctx_to_indices = defaultdict(list)
    for i, ctx in enumerate(contexts):
        ctx_to_indices[ctx].append(i)

    context_cache = {}

    for ctx, idxs in ctx_to_indices.items():
        if ctx in context_cache:
            past0, log_probs0 = context_cache[ctx]
        else:
            enc = tokenizer(ctx, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            init_cache = DynamicCache(config=model.config)
            out0 = model(input_ids=input_ids, past_key_values=init_cache, use_cache=True)
            past0 = out0.past_key_values
            log_probs0 = torch.log_softmax(out0.logits[:, -1, :], dim=-1).squeeze(0)
            context_cache[ctx] = (past0, log_probs0)

        len_groups = defaultdict(list)
        for i in idxs:
            L = len(endings_tokens[i])
            if L == 0:
                results[i] = {
                    "context": contexts[i],
                    "ending": endings[i],
                    "prob": 0.0,
                    "log_prob": float("-inf"),
                }
            else:
                len_groups[L].append(i)

        for L, group in len_groups.items():
            if not group:
                continue

            for start in range(0, len(group), BATCH_SIZE):
                batch_indices = group[start:start + BATCH_SIZE]
                B = len(batch_indices)

                batch_tokens_list = [endings_tokens[i] for i in batch_indices]
                assert all(len(toks) == L for toks in batch_tokens_list)

                batch_tokens = torch.tensor(batch_tokens_list, device=device, dtype=torch.long)

                batch_cache = stack_past_key_values([past0] * B, device)

                out = model(input_ids=batch_tokens, past_key_values=batch_cache, use_cache=True)
                logits = out.logits

                t0_ids = batch_tokens[:, 0]
                t0_logp = log_probs0[t0_ids]

                add_logp = torch.zeros(B, device=device)
                if L > 1:
                    for pos in range(L - 1):
                        lp_pos = torch.log_softmax(logits[:, pos, :], dim=-1)
                        next_ids = batch_tokens[:, pos + 1]
                        add_logp += lp_pos.gather(1, next_ids.unsqueeze(1)).squeeze(1)

                lp_last = torch.log_softmax(logits[:, L - 1, :], dim=-1)
                boundary_mass = torch.logsumexp(lp_last[:, BOUNDARY_IDX], dim=1)

                total_logp = t0_logp + add_logp + boundary_mass

                for j, idx in enumerate(batch_indices):
                    lp = float(total_logp[j].item())
                    results[idx] = {
                        "context": contexts[idx],
                        "ending": endings[idx],
                        "prob": math.exp(lp),
                        "log_prob": lp,
                    }

                del batch_tokens, batch_cache, out, logits, t0_ids, t0_logp, add_logp, lp_last, boundary_mass, total_logp
                if device == "cuda":
                    torch.cuda.empty_cache()

    return results


print("Loading dataset...")
df = pd.read_csv("data/dataset.csv")

print("Computing additional predictors...")

contexts_list = df["context"].tolist()
adjs_list = df["adj"].tolist()
nouns_list = df["noun"].tolist()

print("Computing p_preadj_gpt: P(noun | context)...")
score_preadj = score(contexts_list, nouns_list)
p_preadj_gpt = [r["prob"] for r in score_preadj]
logp_preadj_gpt = [r["log_prob"] for r in score_preadj]

print("Computing p_postadj_gpt: P(noun | context + adj)...")
contexts_plus_adj = [f"{c} {a}" for c, a in zip(contexts_list, adjs_list)]
score_postadj = score(contexts_plus_adj, nouns_list)
p_postadj_gpt = [r["prob"] for r in score_postadj]
logp_postadj_gpt = [r["log_prob"] for r in score_postadj]

print("Computing p_contextfree_both: P(adj + noun | 'This is the ')...")
contextfree_ctx = ["This is the"] * len(df)
adj_noun_phrases = [f"{a} {n}" for a, n in zip(adjs_list, nouns_list)]
score_contextfree_both = score(contextfree_ctx, adj_noun_phrases)
p_contextfree_both = [r["prob"] for r in score_contextfree_both]
logp_contextfree_both = [r["log_prob"] for r in score_contextfree_both]

print("Computing p_contextfree_noun: P(noun | 'This is the ' + adj + ' ')...")
contextfree_plus_adj = [f"This is the {a}" for a in adjs_list]
score_contextfree_noun = score(contextfree_plus_adj, nouns_list)
p_contextfree_noun = [r["prob"] for r in score_contextfree_noun]
logp_contextfree_noun = [r["log_prob"] for r in score_contextfree_noun]

print("Creating output dataframe...")
result_rows = []
for i, row in enumerate(df.itertuples(index=False)):
    result_rows.append({
        "Item": getattr(row, "Item"),
        "ItemExpID": getattr(row, "ItemExpID"),
        "context": getattr(row, "context"),
        "adj": getattr(row, "adj"),
        "noun": getattr(row, "noun"),
        "cond": getattr(row, "cond"),
        "typ": getattr(row, "typ"),
        "p_preadj_gpt": p_preadj_gpt[i],
        "logp_preadj_gpt": logp_preadj_gpt[i],
        "p_postadj_gpt": p_postadj_gpt[i],
        "logp_postadj_gpt": logp_postadj_gpt[i],
        "p_contextfree_both": p_contextfree_both[i],
        "logp_contextfree_both": logp_contextfree_both[i],
        "p_contextfree_noun": p_contextfree_noun[i],
        "logp_contextfree_noun": logp_contextfree_noun[i],
    })

result_df = pd.DataFrame(result_rows)
result_df.to_csv("data/additional_predictors.csv", index=False)

print("Done! Results saved to data/additional_predictors.csv")
