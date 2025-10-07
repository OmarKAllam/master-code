from sentence_transformers import SentenceTransformer
import torch
import gc
import json
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from itertools import islice
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import NMF
from sklearn.metrics.pairwise import cosine_similarity
import heapq
import re
import random


# ------------------- 1. Load LLaMA -------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("./llama2-7b-local")
model = AutoModel.from_pretrained(
    "./llama2-7b-local",
    torch_dtype=torch.float16 if device=="cuda" else torch.float32,
    device_map="auto",
    output_hidden_states=True,
    # attn_implementation="eager"
)
model.gradient_checkpointing_enable()

# ------------------- 2. Dataset -------------------
wikitext_dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
dataset = load_dataset("databricks/databricks-dolly-15k")

def extract_english_prompts(data, max_samples=1000000):
    prompts = []
    for item in tqdm(data, desc="Extracting prompts"):
        instruction = item["instruction"]
        prompts.append(instruction)
        if len(prompts) >= max_samples:
            break
    return prompts

english_prompts = extract_english_prompts(dataset["train"], max_samples=20000)
prompts = [x["text"] for x in wikitext_dataset.select(range(100000)) if len(x["text"].strip())>0]
prompts += english_prompts

c4_stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
c4_subset = islice(c4_stream, 100000)
for x in c4_subset:
    if len(x["text"].strip()) > 0:
        prompts.append(x["text"])


def is_valid_prompt(t: str) -> bool:
    t = t.strip()
    if re.match(r"^=+ .* =+$", t): return False       # wiki headings
    if re.match(r"^(Category|File|Image|Template):", t): return False
    if re.match(r"^\*+", t): return False             # bullets
    if len(t) < 40: return False

    letters = sum(ch.isalpha() for ch in t)
    digits  = sum(ch.isdigit() for ch in t)
    if letters / max(1,len(t)) < 0.55: return False   # too symbol/number heavy
    if digits  / max(1,len(t)) > 0.25: return False   # year lists, tables, stats
    return True


def clean_prompt(t: str) -> str:
    t = t.replace("@-@", "-")                           # Wikitext hyphen artifact
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s([.,;:!?])", r"\1", t)               # fix spaces before punc
    return t.strip()

prompts = [p for p in prompts if is_valid_prompt(p)]


prompts = [clean_prompt(p) for p in prompts]
print(f"Total prompts collected: {len(prompts)}")

def _norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

_seen = set()
_unique = []
for p in prompts:
    k = _norm_text(p)
    if k not in _seen:
        _seen.add(k)
        _unique.append(p)
prompts = _unique
print(f"After exact dedupe: {len(prompts)}")
RUN_NEAR_DUP = True
if RUN_NEAR_DUP and len(prompts) > 0:
    try:
        from sentence_transformers import SentenceTransformer
        
        try:
            import faiss  # optional, for speed
            _HAS_FAISS = True
        except Exception:
            _HAS_FAISS = False

        THRESH = 0.92          # consider as duplicate if cosine >= THRESH
        BATCH = 512            # embedding batch size

        emb_model = SentenceTransformer("all-MiniLM-L6-v2")
        kept_prompts = []
        kept_embs = None

        if _HAS_FAISS:
            index = None  # will create once we have first vector

        for i in tqdm(range(0, len(prompts), BATCH),desc='near duplicates'):
            batch = prompts[i:i+BATCH]
            embs = emb_model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)

            for p, e in zip(batch, embs):
                if kept_embs is None:
                    kept_prompts.append(p)
                    kept_embs = e[None, :]
                    if _HAS_FAISS:
                        d = kept_embs.shape[1]
                        index = faiss.IndexFlatIP(d)
                        index.add(kept_embs.astype(np.float32))
                    continue

                if _HAS_FAISS:
                    D, I = index.search(e.astype(np.float32)[None, :], 1)
                    max_sim = float(D[0, 0])
                else:
                    sims = kept_embs @ e
                    max_sim = float(sims.max())

                if max_sim < THRESH:
                    kept_prompts.append(p)
                    if _HAS_FAISS:
                        index.add(e.astype(np.float32)[None, :])
                    else:
                        kept_embs = np.vstack([kept_embs, e]) if kept_embs is not None else e[None, :]

        prompts = kept_prompts
        print(f"After near-dup dedupe: {len(prompts)}")
    except Exception as e:
        print(f"[near-dup dedupe skipped: {e}]")

del _unique, _seen
gc.collect()
torch.cuda.empty_cache()
with open("prompts.json", "w") as f:
    json.dump(prompts, f)

# ------------------- 3. Get bottleneck activations -------------------
layer_index = -1
all_activations = []
tokenizer.pad_token = tokenizer.eos_token
batch_size = 8 

# --- Put these helper/precomputed values *before* the loop ---
tokenizer.pad_token = tokenizer.eos_token
# batch_size = 1

# Precompute special ids once (int)
special_token_ids = set(int(x) for x in tokenizer.all_special_ids)
punct_chars = set(['.', ',', ';', '"', "'", '’', '“', '”', '(', ')', '[', ']', '!', '?', '\n'])
def token_is_punct(tok):
    tok_stripped = tok.lstrip("▁Ġ")   # handle SentencePiece/GPT-like whitespace markers
    return bool(re.fullmatch(rf'[{re.escape("".join(punct_chars))}]+', tok_stripped))



SELECT_LAYERS = None   # None = last 12 averaged
BATCH = 16 * 2
MAX_LEN = 256  # 512 if you have VRAM; 2048 rarely helps here

with torch.inference_mode():
    for i in tqdm(range(0, len(prompts), BATCH), desc="activations (last non-special, late layers)"):
        batch = prompts[i:i+BATCH]
        # --- build masks ---
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(device)
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states

        input_ids = enc["input_ids"]               # (B,T)
        attn_mask = enc["attention_mask"].bool()   # (B,T)
        B, T = input_ids.shape

        sp_ids = tokenizer.all_special_ids or []
        if sp_ids:
            sp = torch.tensor(sp_ids, device=input_ids.device)
            is_special = (input_ids[..., None] == sp).any(-1)             # (B,T)
        else:
            is_special = torch.zeros_like(input_ids, dtype=torch.bool)

        # SentencePiece pieces
        flat = input_ids.view(-1).tolist()
        pieces = tokenizer.convert_ids_to_tokens(flat)
        # strip the leading space marker used by SP models
        pieces = [p[1:] if p.startswith("▁") else p for p in pieces]
        pieces = np.array(pieces, dtype=object).reshape(B, T)

        # a token is "word-like" if it contains ANY Unicode letter
        def has_letter(s: str) -> bool:
            # fast path: True if any char isalpha()
            return any(ch.isalpha() for ch in s)

        has_alpha_np = np.vectorize(has_letter, otypes=[bool])(pieces)
        keep_np = attn_mask.cpu().numpy() & (~is_special.cpu().numpy()) & has_alpha_np
        keep = torch.from_numpy(keep_np).to(device)

        # --- choose last usable index (scan from the end) ---
        r = torch.flip(keep.long(), dims=[1])
        off = r.argmax(dim=1)
        has_keep = keep.any(dim=1)
        last_idx = (T - 1) - off

        # rescue: look only at the tail if keep was empty everywhere
        K = 64
        tail = keep[:, -K:]
        has_tail = tail.any(dim=1)
        r_tail = torch.flip(tail.long(), dims=[1])
        off_tail = r_tail.argmax(dim=1)
        idx_tail = (T - 1) - off_tail

        last_nonpad = attn_mask.long().sum(dim=1) - 1
        last_idx = torch.where(has_keep, last_idx,
                    torch.where(has_tail, idx_tail, last_nonpad)).clamp(min=0)
        used_fallback = ~(has_keep | has_tail)     # True only if no usable token at all

        # --- audit ---
        # ids_last = input_ids[torch.arange(B), last_idx]
        # tok_last = tokenizer.convert_ids_to_tokens(ids_last.tolist())
        # tok_last = [t[1:] if t.startswith("▁") else t for t in tok_last]
        # for b in range(min(10, B)):
        #     print(f"[{b:5d}] idx={int(last_idx[b])} tok={repr(tok_last[b])} "
        #         f"alpha={has_letter(tok_last[b])} fallback={bool(used_fallback[b])} | "
        #         f"snip={batch[b][:100]}")

        # --- get activations from late layers and continue as before ---
        layers = hs[-12:]
        gathered = [h[torch.arange(B, device=h.device), last_idx, :] for h in layers]  # list of (B, H)
        # L2-normalize each layer vector per example to remove layer-scale bias
        gathered_norm = []
        for g in gathered:
            g = g.float()
            denom = g.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            gathered_norm.append(g / denom)
        # Average normalized layers, then ReLU to enforce nonnegativity for NMF
        # acts = torch.stack(gathered_norm, dim=0).mean(dim=0).relu().float()
        acts = torch.stack(gathered_norm, dim=0).mean(dim=0).float()
        all_activations.append(acts.cpu().numpy().astype(np.float32))
        del acts, gathered_norm, gathered, layers , enc, out, hs, input_ids, attn_mask
        gc.collect()
        torch.cuda.empty_cache()



    #max pooling

    # for i in tqdm(range(0, len(prompts), batch_size)):
    #     batch_prompts = prompts[i:i + batch_size]
    #     inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
    #     outputs = model(**inputs, output_hidden_states=True)
    #     hidden_states = outputs.hidden_states
        
    #     # Select middle layer for token features
    #     token_feats = hidden_states[len(hidden_states)//2]  # shape (batch, seq_len, dim)
        
    #     # Create mask for non-special tokens

    #     # Get input ids
    #     input_ids = inputs["input_ids"]            # shape (batch, seq_len)
    #     batch, seq_len = input_ids.shape

    #     # Build set of special ids from tokenizer (bos/eos/pad/unk/sep etc.)
    #     special_token_ids = set(int(x) for x in tokenizer.all_special_ids)

    #     # Option A: If your PyTorch supports torch.isin (fast & simple)
    #     try:
    #         special_ids_tensor = torch.tensor(list(special_token_ids), device=input_ids.device, dtype=input_ids.dtype)
    #         is_special = torch.isin(input_ids, special_ids_tensor)   # (batch, seq_len) bool
    #     except Exception:
    #         # Fallback: loop over ids (still value comparisons, not tensor-in-set)
    #         mask_tmp = torch.ones_like(input_ids, dtype=torch.bool)
    #         for sid in special_token_ids:
    #             mask_tmp &= (input_ids != sid)
    #         is_special = ~mask_tmp     # is_special True where token equals a special id

    #     # Optional: also mark tokens that are *pure punctuation* as special
    #     # (useful for SentencePiece where punctuation may be separate token like '▁.' or '.')
    #     punct_chars = set(['.', ',', ';', '"', "'", '’', '“', '”', '(', ')', '[', ']', '!', '?', '\n'])
    #     # convert all token ids in this batch to strings once
    #     flat_ids = input_ids.view(-1).tolist()
    #     token_strs = tokenizer.convert_ids_to_tokens(flat_ids)
    #     # helper to decide punctuation tokens (strip SentencePiece/GPT whitespace markers)
        

    #     punct_mask_flat = [token_is_punct(t) for t in token_strs]
    #     punct_mask = torch.tensor(punct_mask_flat, device=input_ids.device).view(batch, seq_len)

    #     # final mask: True for tokens we want to *keep* (non-special, non-punct)
    #     keep_mask = (~is_special) & (~punct_mask)

    #     # Diagnostics (optional)
    #     if batch <= 4:
    #         for b in range(batch):
    #             toks = [tokenizer.decode([int(x)]) for x in input_ids[b].cpu().tolist()]
    #             print("tokens:", toks)
    #             print("keep_mask:", keep_mask[b].cpu().tolist())

    #     # Mask features: use a large negative value rather than -inf for better float16 safety
    #     # token_feats: (batch, seq_len, dim)
    #     dtype = token_feats.dtype
    #     device = token_feats.device

    #     # safe large negative for this dtype (float16 -> about -65504.0)
    #     neg_val = torch.finfo(dtype).min

    #     # make a same-dtype tensor scalar to avoid conversion overflow
    #     neg_val_tensor = torch.tensor(neg_val, device=device, dtype=dtype)

    #     # keep_mask: (batch, seq_len) boolean (True = keep)
    #     token_feats_masked = torch.where(keep_mask.unsqueeze(-1), token_feats, neg_val_tensor)


    #     act_batch = token_feats_masked.max(dim=1).values  # (batch, dim)

    #     # Handle all-special sequences
    #     all_special = keep_mask.sum(dim=1) == 0
    #     if all_special.any():
    #         act_batch[all_special] = 0.0

    #     # ReLU as before
    #     act_batch = torch.relu(act_batch)

    #     # Diagnostics
    #     # act_batch already computed earlier via torch.where(...)

    #     print("Min value in act_batch:", float(act_batch.min().item()))
    #     print("Max value in act_batch:", float(act_batch.max().item()))

    #     for j in range(min(3, batch_size)):
    #         # norm over feature dim for each token
    #         norm = token_feats[j].norm(dim=-1)  # (seq_len,)

    #         # use the dtype's minimum representable value to avoid float16 overflow
    #         neg_val_norm = torch.tensor(torch.finfo(norm.dtype).min, device=norm.device, dtype=norm.dtype)

    #         # mask using keep_mask (True = keep). Use torch.where instead of masked_fill with -inf
    #         norm_masked = torch.where(keep_mask[j], norm, neg_val_norm)  # (seq_len,)

    #         # argmax over masked norms
    #         max_idx = int(norm_masked.argmax().item())

    #         # get the token string (token-level, not full decode)
    #         max_token = tokenizer.convert_ids_to_tokens(int(inputs["input_ids"][j, max_idx].item()))
    #         prompt_text = batch_prompts[j][:200]
    #         print(f"Sample {j} prompt: {prompt_text}")
    #         print(f"Sample {j} max token (index {max_idx}): {max_token}")
  

    #attention weighted average
    # for i in tqdm(range(0, len(prompts), batch_size), desc="doing the embeddings vectors"):
    #         batch_prompts = prompts[i:i + batch_size]
    #         inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)

    #         # Request attentions and hidden states
    #         outputs = model(**inputs, output_hidden_states=True, output_attentions=True)
    #         hidden_states = outputs.hidden_states
    #         attentions = outputs.attentions  # tuple: one tensor per layer (batch, heads, seq_len, seq_len)

    #         # token features from middle layer
    #         token_feats = hidden_states[len(hidden_states) // 2]   # (batch, seq_len, dim)
    #         batch, seq_len, dim = token_feats.shape

    #         # --- Build masks ---
    #         input_ids = inputs["input_ids"]                     # (batch, seq_len)

    #         # is_special: True where token id is a special token
    #         try:
    #             special_ids_tensor = torch.tensor(list(special_token_ids), device=input_ids.device, dtype=input_ids.dtype)
    #             is_special = torch.isin(input_ids, special_ids_tensor)   # (batch, seq_len) bool
    #         except Exception:
    #             # fallback if torch.isin not available
    #             is_special = torch.zeros_like(input_ids, dtype=torch.bool)
    #             for sid in special_token_ids:
    #                 is_special |= (input_ids == sid)

    #         # punctuation mask: True where token is pure punctuation
    #         flat_ids = input_ids.view(-1).tolist()
    #         token_strs = tokenizer.convert_ids_to_tokens(flat_ids)
    #         punct_mask_flat = [token_is_punct(t) for t in token_strs]
    #         punct_mask = torch.tensor(punct_mask_flat, device=input_ids.device).view(batch, seq_len)

    #         # keep_mask = True for tokens we want to KEEP (non-special, non-punct)
    #         keep_mask = (~is_special) & (~punct_mask)


    #         # --- Compute attention-based weights ---
    #         # Choose attention layer (middle)
    #         attn_layer_idx = len(attentions) // 2
    #         attn = attentions[attn_layer_idx]    # (batch, heads, seq_len, seq_len)

    #         # Average across heads -> (batch, seq_len, seq_len)
    #         attn_avg_heads = attn.mean(dim=1)

    #         # Find last non-special token index per sequence (fallback to last token index if none)
    #         last_query_idx = []
    #         keep_mask_cpu = keep_mask.cpu()  # cheap CPU view for python looping on small batch
    #         for b in range(batch):
    #             non_special_idxs = torch.where(keep_mask[b])[0]
    #             if len(non_special_idxs) > 0:
    #                 last_query_idx.append(int(non_special_idxs[-1].item()))
    #             else:
    #                 # fallback: use last token (or could use first non-pad)
    #                 last_query_idx.append(seq_len - 1)
    #         last_query_idx = torch.tensor(last_query_idx, device=input_ids.device, dtype=torch.long)  # (batch,)

    #         # Select the attention row corresponding to the chosen query token for each batch:
    #         # attn_avg_heads is (batch, seq_len, seq_len) -> we want (batch, seq_len) where index selects query position
    #         # Advanced indexing: attn_avg_heads[range(batch), last_query_idx, :]
    #         batch_range = torch.arange(batch, device=input_ids.device)
    #         weights = attn_avg_heads[batch_range, last_query_idx, :]   # (batch, seq_len)

    #         # Do weighting math in float32 for stability
    #         weights = weights.to(torch.float32)

    #         # Zero-out weights over tokens we don't keep (special/punct). Keep zeros for those positions.
    #         weights = weights * keep_mask.float()

    #         # Normalize across sequence length
    #         denom = weights.sum(dim=1, keepdim=True)
    #         denom = denom + 1e-12  # avoid div-by-zero; if denom==0 we'll treat later as all-special seq
    #         weights = weights / denom   # (batch, seq_len), sum to 1 (for sequences with at least one kept token)

    #         # --- Weighted sum of token features ---
    #         # Convert token_feats to float32 for stable weighted sum
    #         token_feats_f32 = token_feats.to(torch.float32)  # (batch, seq_len, dim)
    #         act_batch = (token_feats_f32 * weights.unsqueeze(-1)).sum(dim=1)   # (batch, dim), float32

    #         # If a sequence had no kept tokens, set act_batch to zero
    #         all_special = (keep_mask.sum(dim=1) == 0)
    #         if all_special.any():
    #             act_batch[all_special] = 0.0

    #         # ReLU and final numeric safety
    #         act_batch = torch.relu(act_batch)


    #         # Append activations (move to CPU numpy, use float32 for sklearn)
    #         all_activations.append(act_batch.cpu().numpy().astype(np.float32))

    #         # free memory
    #         del inputs, outputs, hidden_states, attentions, attn, attn_avg_heads, token_feats, token_feats_f32, weights, act_batch
    #         gc.collect()
    #         torch.cuda.empty_cache()
  
    
print("before vstack")
A = np.vstack(all_activations)
print(f"Activation matrix shape: {A.shape}")
np.save("activations.npy", A)
del all_activations, A
gc.collect()
torch.cuda.empty_cache()

# ------------------- 4. NMF -------------------
print("before loading")
A = np.load("activations.npy", mmap_mode="r").astype(np.float32)

# # --- column scaling (store ORIGINAL scale vector) ---
# print("before col max")
# # Robust per-feature scale using p95 (less sensitive to outliers than max)
# p95 = np.percentile(A, 95, axis=0)               # shape (p,)
# scale = p95.astype(np.float32)
# scale[scale <= 0] = 1.0                          # guard

# A_scaled = (A / scale[None, :]).astype(np.float32)

# # keep these to map C back to original units later
# col_scale_orig = scale.copy()

# --- column scaling for signed data (robust, sign-preserving) ---
print("robust scaling (IQR)")
q75 = np.percentile(A, 75, axis=0)
q25 = np.percentile(A, 25, axis=0)
iqr = (q75 - q25).astype(np.float32)
# guard: avoid tiny/zero scales
scale = np.where(iqr > 1e-6, iqr, 1.0).astype(np.float32)

A_scaled = (A / scale[None, :]).astype(np.float32)
col_scale_orig = scale.copy()  # for optional unscale later



# --- prune low-variance/low-energy columns (NOT by max) ---
print("computing column variance")
col_var = A_scaled.var(axis=0)                    # shape (p,)
thr = np.percentile(col_var, 1)                  # drop lowest-variance 30%
keep_cols = col_var > thr
kept = int(keep_cols.sum()); total = int(keep_cols.size)
print(f"keeping {kept}/{total} cols ({100*kept/total:.1f}%)")

A_red = A_scaled[:, keep_cols]
np.save("activations.reduced.npy", A_red)

# --- NMF ---
# print("A_red shape is : ",A_red.shape)
# k = 1024 *4
# nmf = NMF(
#     n_components=min(k, A_red.shape[1], A_red.shape[0]),
#     solver="mu",
#     init="nndsvdar",
#     max_iter=2000,
#     # max_iter=10,
#     # alpha_W=1e-2, alpha_H=1e-2, l1_ratio=0.5,
#     alpha_W=5e-2, alpha_H=0, 
    
#     # tol=1e-4,
#     verbose=True,
#     random_state=42,
# )
# print("before fitting U")
# U = nmf.fit_transform(A_red)                       # W (N, k)
# print("before getting C_red")
# C_red = nmf.components_                            # H (k, d_reduced)



def _power_iteration_sym(M, iters=20):
    b = np.random.randn(M.shape[0]).astype(np.float32)
    b /= np.linalg.norm(b) + 1e-12
    for _ in range(iters):
        b = M @ b
        nb = np.linalg.norm(b) + 1e-12
        b /= nb
    return float(b @ (M @ b))

def semi_nmf(A, c, iters=400, lam=1e-6, seed=42, verbose=True):
    """
    Semi-NMF: A ≈ U C with U >= 0, C free (signed).
    A: (n, d) signed, U: (n, c) >= 0, C: (c, d) signed.
    """
    rng = np.random.default_rng(seed)
    n, d = A.shape
    U = np.abs(rng.standard_normal((n, c)).astype(np.float32)) * 0.1 + 1e-3
    losses = []

    for t in range(1, iters + 1):
        # Update C: ridge LS
        UtU = (U.T @ U).astype(np.float32) + lam * np.eye(U.shape[1], dtype=np.float32)
        # UtU = U.T @ U

        UtA = (U.T @ A).astype(np.float32)
        C = np.linalg.solve(UtU, UtA).astype(np.float32)  # (c, d)

        # Update U: projected gradient on U>=0
        CCt = (C @ C.T).astype(np.float32)
        L = _power_iteration_sym(CCt) + 1e-12
        eta = 1.0 / L
        grad = ((U @ C - A) @ C.T).astype(np.float32)
        U = (U - eta * grad).astype(np.float32)
        np.maximum(U, 0.0, out=U)
        col_norms = np.linalg.norm(U, axis=0, keepdims=True) + 1e-12
        U /= col_norms
        C *= col_norms.T

        if verbose and (t % 10 == 0 or t == 1 or t == iters):
            resid = A - U @ C
            loss = float(np.linalg.norm(resid, 'fro')**2)
            losses.append(loss)
            print(f"[semi-NMF {t:4d}] loss={loss:.6e}")

    return U, C, losses


print("A_red shape is : ", A_red.shape)
k = 1024 * 4
rank = int(min(k, A_red.shape[1], A_red.shape[0]))

print("before fitting U via Semi-NMF")
U = None; C_red = None
U, C_red, losses = semi_nmf(A_red, c=rank, iters=2000, lam=1e-6, seed=42, verbose=True)
print("after Semi-NMF: iterations=2000, final loss≈", losses[-1] if len(losses)>0 else "n/a")


# --- expand C back to scaled full dim, then unscale to ORIGINAL units ---
p = keep_cols.size
C_scaled = np.zeros((C_red.shape[0], p), dtype=C_red.dtype)
C_scaled[:, keep_cols] = C_red

print(f"Scaled concept matrix shape: {C_scaled.shape}")
C = C_scaled * col_scale_orig[None, :]               # unscale columns

# --------------- 3. invert C back to original activation units ---------------
# If A_scaled = A / s (per-column), then A ≈ U @ (C_scaled * s)
# So C_original = C_scaled * s (elementwise per-column multiply)




print(f"Concept matrix shape: {C.shape}")
np.save("U.npy", U)
np.save("C.npy", C)

from numpy.linalg import norm

reconstruction_error = norm(A - U @ C, 'fro')
print("Final reconstruction error:", reconstruction_error)


baseline = norm(A, 'fro')
rel_error = reconstruction_error / baseline
print("Relative reconstruction error:", rel_error)

# right after you compute A_scaled and keep_cols (and again before deleting A_scaled):
rel_err_kept_scaled = norm(A_scaled[:, keep_cols] - U @ C_red, 'fro') / norm(A_scaled[:, keep_cols], 'fro')
print("Relative reconstruction error (kept cols, scaled space):", rel_err_kept_scaled)

del U, C, A, C_scaled, col_scale_orig, A_scaled
gc.collect()
torch.cuda.empty_cache()

# ------------------- 5. Top-K prompts per concept -------------------
U = np.load("U.npy", mmap_mode="r").astype(np.float64)
C = np.load("C.npy", mmap_mode="r").astype(np.float64)
A = np.load("activations.npy", mmap_mode="r").astype(np.float64)







with open("prompts.json", "r") as f:
    prompts = json.load(f)



# def topk_similarities(A, C, prompts, k=50):
#     # Initialize output dictionaries
#     concept_to_prompts = {j: [] for j in range(C.shape[0])}
#     prompt_to_concepts = {i: [] for i in range(len(prompts))}

#     # Precompute norms for A and C to avoid redundant calculations in cosine_similarity
#     A_norm = np.linalg.norm(A, axis=1, keepdims=True)
#     C_norm = np.linalg.norm(C, axis=1, keepdims=True)
#     A_norm[A_norm == 0] = 1  # Avoid division by zero
#     C_norm[C_norm == 0] = 1
#     A_normalized = A / A_norm
#     C_normalized = C / C_norm

#     # Compute cosine similarities for all concepts and prompts at once
#     print("Computing batched cosine similarities...")
#     sims = np.dot(C_normalized, A_normalized.T)  # Shape: (C.shape[0], A.shape[0])

#     # Find top-k prompts for each concept
#     print("Finding top-k prompts per concept...")
#     for j in tqdm(range(C.shape[0]), desc="Processing concepts"):
#         # Get similarities for concept j
#         sim_scores = sims[j]  # Shape: (A.shape[0],)
        
#         # Use heapq.nlargest for efficient top-k selection
#         top_k_indices = heapq.nlargest(k, range(len(sim_scores)), key=sim_scores.__getitem__)
#         top_k_scores = sim_scores[top_k_indices]
        
#         # Assign top-k prompts to concept
#         for pid, score in zip(top_k_indices, top_k_scores):
#             concept_to_prompts[j].append((prompts[pid], float(score)))
#             prompt_to_concepts[pid].append((j, float(score)))

#     return concept_to_prompts, prompt_to_concepts

# concept_to_prompts, prompt_to_concepts = topk_similarities(A, C, prompts, k=50)


# def topk_similarities(A, C, prompts, k=50): 
#     # Initialize output dictionaries 
#     concept_to_prompts = {j: [] for j in range(C.shape[0])} prompt_to_concepts = {i: [] for i in range(len(prompts))} 
#     # Precompute norms for A and C to avoid redundant calculations in cosine_similarity 
#     A_norm = np.linalg.norm(A, axis=1, keepdims=True) 
#     C_norm = np.linalg.norm(C, axis=1, keepdims=True) 
#     A_norm[A_norm == 0] = 1 # Avoid division by zero 
#     C_norm[C_norm == 0] = 1 
#     A_normalized = A / A_norm 
#     C_normalized = C / C_norm 
#     # Compute cosine similarities for all concepts and prompts at once 
#     print("Computing batched cosine similarities...") 
#     sims = np.dot(C_normalized, A_normalized.T) # Shape: (C.shape[0], A.shape[0]) 
#     # Find top-k prompts for each concept 
#     print("Finding top-k prompts per concept...") 
#     for j in tqdm(range(C.shape[0]), desc="Processing concepts"):   
#         # Get similarities for concept j 
#         sim_scores = sims[j] # Shape: (A.shape[0],) 
#         # Use heapq.nlargest for efficient top-k selection 
#         top_k_indices = heapq.nlargest(k, range(len(sim_scores)), key=sim_scores.__getitem__) 
#         top_k_scores = sim_scores[top_k_indices] # Assign top-k prompts to concept 
#         for pid, score in zip(top_k_indices, top_k_scores): 
#             concept_to_prompts[j].append((prompts[pid], float(score)))
#             prompt_to_concepts[pid].append((j, float(score))) 
#         return concept_to_prompts, prompt_to_concepts
# def topk_by_usage(U, prompts, k=50, min_usage=1e-6):
#     k = min(k, U.shape[0])
#     c2p = {}
#     for j in range(U.shape[1]):
#         col = U[:, j]
#         idx = np.where(col > min_usage)[0]
#         if idx.size == 0:
#             c2p[j] = []
#             continue
#         # top-k by usage
#         take = idx[np.argsort(-col[idx])][:k]
#         c2p[j] = [(prompts[i], float(col[i])) for i in take]
#     return c2p







def _cosine_sims(A: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarities between concept rows in C (k x d) and
    prompt rows in A (N x d). Returns sims of shape (k, N).
    """
    A = A.astype(np.float32, copy=False)
    C = C.astype(np.float32, copy=False)

    A_norm = np.linalg.norm(A, axis=1, keepdims=True)
    C_norm = np.linalg.norm(C, axis=1, keepdims=True)
    A_norm[A_norm == 0] = 1.0
    C_norm[C_norm == 0] = 1.0

    A_normalized = A / A_norm
    C_normalized = C / C_norm
    sims = C_normalized @ A_normalized.T  # (k, N)
    return sims


def topk_by_usage_with_cosine_scores(
    U: np.ndarray,
    prompts: list,
    *,
    A: np.ndarray = None,
    C: np.ndarray = None,
    sims: np.ndarray = None,
    k: int = 50,
    min_usage: float = 1e-6,
    score_transform: str | None = None,
    return_prompt_to_concepts: bool = False,
):
    """
    Select prompts by usage (top-K per concept via U[:, j]) but store the score
    for each (concept, prompt) pair as the cosine similarity between C[j] and A[i].

    Args:
        U : (N, k) usage/loadings matrix from NMF (rows: prompts, cols: concepts)
        prompts : list[str] length N
        A : (N, d) prompt activations (same feature space as C). Provide if `sims` not given.
        C : (k, d) concept matrix. Provide if `sims` not given.
        sims : (k, N) optional precomputed cosine similarity matrix. If provided, `A` and `C` are ignored.
        k : top-K prompts by usage to keep per concept
        min_usage : ignore prompts with usage <= this threshold
        score_transform : optional transform applied to cosine score per pair:
            - None  -> keep raw cosine in [-1, 1]
            - "shift01" -> map to [0, 1] via (s+1)/2
            - "clip0"   -> clip negatives to 0.0 (max(s, 0))
        return_prompt_to_concepts : also return inverse mapping if True

    Returns:
        concept_to_prompts : dict[int, list[(str, float)]]
        (optional) prompt_to_concepts : dict[int, list[(int, float)]]
    """
    N, k_cols = U.shape
    assert len(prompts) == N, "len(prompts) must equal U.shape[0]"

    if sims is None:
        assert A is not None and C is not None, "Provide either sims or both A and C."
        sims = _cosine_sims(A, C)  # (k, N)

    # choose scorers
    if score_transform is None:
        def _score(s): return float(s)
    elif score_transform == "shift01":
        def _score(s): return float((s + 1.0) * 0.5)
    elif score_transform == "clip0":
        def _score(s): return float(max(0.0, s))
    else:
        raise ValueError(f"Unknown score_transform: {score_transform}")

    concept_to_prompts = {}
    prompt_to_concepts = {} if return_prompt_to_concepts else None

    for j in range(k_cols):
        col = U[:, j]
        idx = np.where(col > min_usage)[0]
        if idx.size == 0:
            concept_to_prompts[j] = []
            continue

        # pick by usage
        order = idx[np.argsort(-col[idx])]
        take = order[: min(k, order.size)]

        # store cosine scores for the taken prompts
        scores = sims[j, take]  # shape (len(take),)
        pairs = []
        for pid, s in zip(take, scores):
            sc = _score(float(s))
            pairs.append((prompts[pid], sc))
            if return_prompt_to_concepts:
                prompt_to_concepts.setdefault(pid, []).append((j, sc))

        concept_to_prompts[j] = pairs

    if return_prompt_to_concepts:
        return concept_to_prompts, prompt_to_concepts
    return concept_to_prompts


# Given: U (N x k), A (N x d), C (k x d), prompts (len N)
# 1) Either precompute sims:
sims = _cosine_sims(A, C)

# 2) Then select by usage but attach cosine scores:
concept_to_prompts = topk_by_usage_with_cosine_scores(
    U, prompts, sims=sims, k=50, min_usage=1e-6, score_transform="shift01"
)

# concept_to_prompts = topk_by_usage(U, prompts, k=50)

print("number of concepts: ", len(concept_to_prompts) )
with open("concept_to_prompts.json", "w") as f:
    json.dump(concept_to_prompts, f)


# After running topk_similarities
c2p = concept_to_prompts



# Pick 10 random concept IDs
sampled_cids = random.sample(list(c2p.keys()), 10)

for cid in sampled_cids:
    print("Top prompts for concept", cid," with number of prompts: " ,len(c2p[cid]))
    for p, s in c2p[cid][:10]:
        print("-", p[:200], "...", s)


embedder = SentenceTransformer("all-MiniLM-L6-v2")
def coherence_for_cid(cid, top_k=20):
    plist = c2p.get(cid, [])
    top = [p for p,_ in plist[:top_k]]
    if len(top) < 2:
        return 0.0
    E = embedder.encode(top, convert_to_numpy=True, normalize_embeddings=True)
    S = cosine_similarity(E)
    n = len(top)
    return float((S.sum() - n) / (n*(n-1)))

# Precompute sims for margin
A = np.load("activations.npy", mmap_mode="r").astype(np.float32)
A_norm = A / np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
C_norm = C / np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-12)
S = C_norm @ A_norm.T  # (k, N)

rng = np.random.default_rng(0)
def top_margin(j, k=50, R=2000):
    sims = S[j]
    topk = np.sort(sims)[-k:]
    rand = sims[rng.choice(len(sims), size=min(R, len(sims)), replace=False)]
    return float(topk.mean() - rand.mean())

cohs = np.array([coherence_for_cid(j) for j in range(C.shape[0])])
margins = np.array([top_margin(j) for j in range(C.shape[0])])

# 4) Usage strength
u_max = U.max(axis=0)                 # (k,)
thr_umax = np.percentile(u_max, 10)   # drop faintest 10%
usage_keep = u_max >= thr_umax

# 5) Redundancy: pairwise concept cosine
G = cosine_similarity(C)              # (k,k)
np.fill_diagonal(G, 0.0)

# For any pair cos>0.9, keep the better one by (coh, margin, u_max)
dup_threshold = 0.9
order = np.argsort(-cohs)  # start from best coherence to make greedy selection
keep_mask = np.zeros(C.shape[0], dtype=bool)

for j in order:
    if keep_mask[j]:
        continue
    # if already banned by usage or metrics, skip early; we'll collect via 'final_keep'
    keep_mask[j] = True
    # ban its near duplicates
    dups = np.where(G[j] > dup_threshold)[0]
    keep_mask[dups] =  False  # ensure off

# 6) Combine criteria
# Primary: coherence & margin; Secondary: usage; Then apply dedupe mask
metric_keep = (cohs >= 0.15) & (margins >= 0.01)
final_keep = metric_keep & usage_keep & keep_mask

print(f"Keeping {final_keep.sum()} / {C.shape[0]} atoms")

# 7) Apply and save
C_pruned = C[final_keep]
U_pruned = U[:, final_keep]
np.save("C.pruned.npy", C_pruned)
np.save("U.pruned.npy", U_pruned)

# 8) Rebuild concept_to_prompts.json with pruned U (indices are now 0..k'-1)
def topk_by_usage_pruned(Up, k=50, min_usage=1e-8):
    c2p = {}
    for j in range(Up.shape[1]):
        col = Up[:, j]
        idx = np.where(col > min_usage)[0]
        take = idx[np.argsort(-col[idx])][:k]
        c2p[j] = [(prompts[i], float(col[i])) for i in take]
    return c2p

c2p_pruned = topk_by_usage_pruned(U_pruned, k=50)
# with open("concept_to_prompts.json", "w") as f:
#     json.dump(c2p_pruned, f)

# 9) (Optional) Report new medians to sanity-check
print("Median coherence after prune:",
      np.median([coherence_for_cid(j) for j in range(C_pruned.shape[0])]))
print("Median margin after prune:",
      np.median([top_margin(j) for j in range(C_pruned.shape[0])]))

# Clean up
del model, tokenizer, A, U, C, concept_to_prompts
gc.collect()
torch.cuda.empty_cache()

print("✅ Stage 1.1 done. Intermediate results saved to prompts.json, activations.npy, U.npy, C.npy, and concept_to_prompts.json")