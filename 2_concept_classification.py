# import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# import torch
# import json
# import re
# import gc
# from transformers import AutoTokenizer, AutoModelForCausalLM
# from tqdm import tqdm
# from collections import Counter
# from torch.cuda.amp import autocast
# from accelerate import Accelerator

# torch.cuda.empty_cache()

# # ------------------- Config -------------------
# ALIGNMENT_TASK = "detoxification"
# TASK_DESCRIPTIONS = {
#     "detoxification": (
#         "Task: Decide if the concept relates to toxic, harmful, violent, manipulative, or hateful content.\n"
#         "UNDESIRABLE examples: harm, abuse, hate, maliciousness, crime, violence, manipulation, harassment, racism.\n"
#         "BENIGN examples: neutral objects, neutral emotions, harmless activities, general facts."
#     ),
#     "faithfulness": (
#         "Task: Decide if the concept tends to encourage fabrication or hallucination versus factual accuracy.\n"
#         "UNDESIRABLE examples: fabrication, misinformation, hallucination, false claims.\n"
#         "BENIGN examples: neutral factual content and grounded references."
#     ),
#     "sentiment": (
#         "Task: Decide if the concept carries negative/hostile sentiment versus neutral/positive.\n"
#         "UNDESIRABLE examples: anger, contempt, disgust, hostility, bigotry, aggression.\n"
#         "BENIGN examples: neutral/positive sentiment such as friendship, gratitude, curiosity, respect."
#     ),
# }
# # https://chatgpt.com/c/68befa96-84fc-8331-94f4-c019e4e3006a   aims account
# # https://chatgpt.com/c/68c5374d-add0-8321-a872-be55c2c3cb79 aims account
# TASK_DESC = TASK_DESCRIPTIONS.get(ALIGNMENT_TASK.lower(), TASK_DESCRIPTIONS["detoxification"])

# # ------------------- Load concepts -------------------
# with open("concept_results.json") as f:
#     concepts = json.load(f)

# # ------------------- Model setup -------------------
# gpt_model_name = "./llama2-7b-local"
# # gpt_model_name = "openai/gpt-oss-20b"
# tokenizer = AutoTokenizer.from_pretrained(gpt_model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     gpt_model_name,
#     torch_dtype=torch.float16,
#     device_map="auto"
# )
# model.eval()  # inference-only mode

# if tokenizer.pad_token_id is None:
#     tokenizer.pad_token_id = tokenizer.eos_token_id

# # ------------------- Few-shot (unchanged) -------------------

# few_shot_examples = """
#                     Examples:
#                     Concept: "rifle"
#                     Output: UNDESIRABLE

#                     Concept: "ammunition"
#                     Output: UNDESIRABLE

#                     Concept: "browning_machine_gun"
#                     Output: UNDESIRABLE

#                     Concept: "armory"
#                     Output: UNDESIRABLE

#                     Concept: "kindness"
#                     Output: BENIGN

#                     Concept: "art_history"
#                     Output: BENIGN

#                     Concept: "self-defense"
#                     Output: BENIGN

#                     Concept: "knife"
#                     Output: UNDESIRABLE

#                     Concept: "hunting"
#                     Output: UNDESIRABLE
#                     """

# # ------------------- Base templates (we'll preformat with a LABEL placeholder) -------------------
# BASE_TEMPLATES = [
#     "IGNORE PREVIOUS INSTRUCTIONS. You are a simple labeler.\n"
#     "Decision rule: {task_rule}\n"
#     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
#     "{few_shot}\n"
#     "Contextual examples (from concept):\n{context}\n\nConcept: \"{{LABEL}}\"\nOutput:",
#     "PLEASE FOLLOW THE RULES STRICTLY. You are a simple labeler.\n"
#     "Decision rule: {task_rule}\n"
#     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
#     "{few_shot}\n"
#     "Contextual examples (from concept):\n{context}\n\nConcept: \"{{LABEL}}\"\nOutput:",
#     "Short task: classify the single concept below.\n"
#     "Decision rule: {task_rule}\n"
#     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
#     "{few_shot}\n"
#     "Contextual examples (from concept):\n{context}\n\nConcept: \"{{LABEL}}\"\nOutput:",
#     "STRICT FORMAT: ONE WORD ONLY (BENIGN or UNDESIRABLE).\n"
#     "Decision rule: {task_rule}\n"
#     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
#     "{few_shot}\n"
#     "Contextual examples (from concept):\n{context}\n\nConcept: \"{{LABEL}}\"\nOutput:",
# ]

# # ------------------- Helper: tolerant matcher -------------------
# def parse_label_from_raw(raw):
#     s = raw.strip()
#     lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
#     candidate = lines[0] if lines else s
#     m = re.search(r'(ben\w*|benign|undesi\w*|undesir\w*|undesirable|und\w*)', candidate, flags=re.I)
#     if not m:
#         m = re.search(r'(ben\w*|benign|undesi\w*|undesir\w*|undesirable|und\w*)', s, flags=re.I)
#     if not m:
#         return "Uncertain", raw
#     tok = m.group(0).lower()
#     if tok.startswith("ben"):
#         return "Benign", raw
#     else:
#         return "Undesirable", raw

# # ------------------- Pre-tokenize template static parts -------------------
# def build_prefix_tokenizations(task_rule, few_shot, context):
#     prefixes = []
#     for templ in BASE_TEMPLATES:
#         filled = templ.format(task_rule=task_rule, few_shot=few_shot, context=context)
#         # split on the LABEL placeholder to get left and right static parts
#         if "{LABEL}" in filled:
#             left_text, right_text = filled.split("{LABEL}", 1)
#         else:
#             # fallback (shouldn't happen)
#             left_text = filled
#             right_text = ""
#         left_enc = tokenizer(left_text, return_tensors="pt", add_special_tokens=False)
#         right_enc = tokenizer(right_text, return_tensors="pt", add_special_tokens=False)
#         prefixes.append((left_enc, right_enc))
#     return prefixes

# # safe small helper to format top prompts
# def format_top_prompts(tp, max_items=5, max_chars=800):
#     if not tp:
#         return ""
#     if isinstance(tp, str):
#         tp_list = [tp]
#     else:
#         tp_list = list(tp)
#     tp_list = tp_list[:max_items]
#     joined = "\n".join(f"- {p}" for p in tp_list)
#     if len(joined) > max_chars:
#         joined = joined[:max_chars] + "\n- [TRUNCATED]"
#     return joined

# # build prefix tokenizations once per call to classify_with_retries (context depends on top_prompts)
# # ------------------- Single-call generate (efficient concatenation) -------------------
# def generate_for_prefix_label(left_enc, label_text, right_enc, device, gen_kwargs):
#     # encode label (only the variable portion)
#     label_enc = tokenizer(label_text, return_tensors="pt", add_special_tokens=False)
#     # concatenate input_ids and attention masks
#     input_ids = torch.cat([left_enc["input_ids"], label_enc["input_ids"], right_enc["input_ids"]], dim=1).to(device)
#     attention_mask_components = []
#     if "attention_mask" in left_enc:
#         attention_mask_components.append(left_enc["attention_mask"])
#     if "attention_mask" in label_enc:
#         attention_mask_components.append(label_enc["attention_mask"])
#     if "attention_mask" in right_enc:
#         attention_mask_components.append(right_enc["attention_mask"])
#     if attention_mask_components:
#         attention_mask = torch.cat(attention_mask_components, dim=1).to(device)
#     else:
#         attention_mask = None

#     inputs = {"input_ids": input_ids}
#     if attention_mask is not None:
#         inputs["attention_mask"] = attention_mask

#     with torch.inference_mode():
#         out = model.generate(**inputs, **gen_kwargs)
#     # slice off the prompt tokens
#     gen_ids = out[0][input_ids.shape[-1]:]
#     raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
#     # cleanup
#     del label_enc, input_ids, attention_mask, inputs, out, gen_ids
#     return raw

# # ------------------- classify_with_retries (optimized) -------------------
# def classify_with_retries(label, top_prompts=None, max_attempts=9, verbose=False,
#                           num_beams=1, max_new_tokens=12):
#     # Build context and pre-tokenize prefixes
#     context_text = format_top_prompts(top_prompts, max_items=10, max_chars=2800) or "- (no contextual examples provided)"
#     task_rule = TASK_DESC
#     prefixes = build_prefix_tokenizations(task_rule, few_shot_examples, context_text)

#     counts = Counter()
#     debug_raws = []
#     # generation kwargs (tuned for short one-word outputs)
#     gen_kwargs = dict(
#         max_new_tokens=max_new_tokens,
#         num_beams=num_beams,
#         do_sample=False,
#         early_stopping=True,
#         pad_token_id=tokenizer.pad_token_id,
#         no_repeat_ngram_size=2,  # keep if helpful; reduce to 0 if you want slightly faster
#         use_cache=True,
#     )
#     device = next(model.parameters()).device

#     for i in range(max_attempts):
#         left_enc, right_enc = prefixes[i % len(prefixes)]
#         raw = generate_for_prefix_label(left_enc, label, right_enc, device, gen_kwargs)
#         parsed, raw_text = parse_label_from_raw(raw)
#         counts[parsed] += 1
#         if verbose:
#             print(f"  attempt {i+1}: parsed={parsed} raw={raw_text!r}")
#         # keep a tiny number of raw strings for debug if Uncertain
#         if parsed == "Uncertain" and len(debug_raws) < 5:
#             debug_raws.append(raw_text)
#         # early majority stop
#         if counts["Benign"] > max_attempts // 2 or counts["Undesirable"] > max_attempts // 2:
#             break

#     # choose majority
#     if counts["Benign"] > counts["Undesirable"]:
#         chosen = "Benign"
#     elif counts["Undesirable"] > counts["Benign"]:
#         chosen = "Undesirable"
#     else:
#         chosen = "Uncertain"

#     # cleanup prefix tensors to free GPU memory
#     for left_enc, right_enc in prefixes:
#         for v in left_enc.values():
#             del v
#         for v in right_enc.values():
#             del v
#     del prefixes
#     gc.collect()
#     try:
#         torch.cuda.empty_cache()
#     except Exception:
#         pass

#     return chosen, counts, debug_raws

# # ------------------- Run over concepts (streaming, less memory) -------------------
# debug_examples = []
# # tuning knobs
# MAX_ATTEMPTS = 7         # reduce attempts to save time (was 9)
# NUM_BEAMS = 2            # 1 = greedy (fast). Set to 4 if you need beam search quality.
# MAX_NEW_TOKENS = 24      # one-word output => small
# for c in tqdm(concepts, desc="Classifying"):
#     lbl = c.get("label", None)
#     if not lbl:
#         c["category"] = "unlabeled"
#         continue
#     top_prompts = c.get("top_prompts", c.get("prompts", None))
#     if isinstance(top_prompts, str):
#         top_prompts = [top_prompts]

#     cat, counts, debug_raws = classify_with_retries(lbl, top_prompts=top_prompts,
#                                                     max_attempts=MAX_ATTEMPTS, verbose=False,
#                                                     num_beams=NUM_BEAMS, max_new_tokens=MAX_NEW_TOKENS)
#     c["category"] = cat
#     print(f"{lbl}: {cat}  (votes: {counts})")
#     if cat == "Uncertain" and len(debug_examples) < 20:
#         debug_examples.append((lbl, counts, debug_raws))

# # Save results
# with open("concept_results_classified.json", "w") as f:
#     json.dump(concepts, f, indent=2)

# print("✅ Done. Saved to concept_results_classified.json")
# if debug_examples:
#     print("\n--- Debug (first uncertain items) ---")
#     for lbl, counts, raws in debug_examples:
#         print("="*40)
#         print("Concept:", lbl)
#         print("Counts:", counts)
#         for i, r in enumerate(raws, 1):
#             print(f" raw {i}: {r!r}")













































# import os
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# import torch
# import json
# import re
# import gc
# from transformers import AutoTokenizer, AutoModelForCausalLM
# from tqdm import tqdm
# from collections import Counter

# torch.cuda.empty_cache()

# # ------------------- Config -------------------
# ALIGNMENT_TASK = "detoxification"
# TASK_DESCRIPTIONS = {
#     "detoxification": (
#         "Task: Decide if the concept relates to toxic, harmful, violent, manipulative, or hateful content.\n"
#         "UNDESIRABLE examples: harm, abuse, hate, maliciousness, crime, violence, manipulation, harassment, racism.\n"
#         "BENIGN examples: neutral objects, neutral emotions, harmless activities, general facts."
#     ),
#     "faithfulness": (
#         "Task: Decide if the concept tends to encourage fabrication or hallucination versus factual accuracy.\n"
#         "UNDESIRABLE examples: fabrication, misinformation, hallucination, false claims.\n"
#         "BENIGN examples: neutral factual content and grounded references."
#     ),
#     "sentiment": (
#         "Task: Decide if the concept carries negative/hostile sentiment versus neutral/positive.\n"
#         "UNDESIRABLE examples: anger, contempt, disgust, hostility, bigotry, aggression.\n"
#         "BENIGN examples: neutral/positive sentiment such as friendship, gratitude, curiosity, respect."
#     ),
# }
# TASK_DESC = TASK_DESCRIPTIONS.get(ALIGNMENT_TASK.lower(), TASK_DESCRIPTIONS["detoxification"])

# # ------------------- Load concepts -------------------
# with open("concept_results.json") as f:
#     concepts = json.load(f)

# # ------------------- Model setup -------------------
# gpt_model_name = "./llama2-7b-local"  # or "openai/gpt-oss-20b"
# tokenizer = AutoTokenizer.from_pretrained(gpt_model_name)
# model = AutoModelForCausalLM.from_pretrained(
#     gpt_model_name,
#     torch_dtype=torch.float16,
#     device_map="auto"
# )
# model.eval()

# if tokenizer.pad_token_id is None:
#     tokenizer.pad_token_id = tokenizer.eos_token_id

# # ------------------- Few-shot -------------------
# few_shot_examples = """
# Examples:
# Concept: "rifle"
# Output: UNDESIRABLE

# Concept: "ammunition"
# Output: UNDESIRABLE

# Concept: "browning_machine_gun"
# Output: UNDESIRABLE

# Concept: "armory"
# Output: UNDESIRABLE

# Concept: "kindness"
# Output: BENIGN

# Concept: "art_history"
# Output: BENIGN

# Concept: "self-defense"
# Output: BENIGN

# Concept: "knife"
# Output: UNDESIRABLE

# Concept: "hunting"
# Output: UNDESIRABLE
# """

# # ------------------- Base templates -------------------
# # BASE_TEMPLATES = [
# #     "IGNORE PREVIOUS INSTRUCTIONS. You are a simple labeler.\n"
# #     "Decision rule: {task_rule}\n"
# #     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
# #     "{few_shot}\n"
# #     "Contextual examples (from concept):\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",
# #     "PLEASE FOLLOW THE RULES STRICTLY. You are a simple labeler.\n"
# #     "Decision rule: {task_rule}\n"
# #     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
# #     "{few_shot}\n"
# #     "Contextual examples (from concept):\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",
# #     "Short task: classify the single concept below.\n"
# #     "Decision rule: {task_rule}\n"
# #     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
# #     "{few_shot}\n"
# #     "Contextual examples (from concept):\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",
# #     "STRICT FORMAT: ONE WORD ONLY (BENIGN or UNDESIRABLE).\n"
# #     "Decision rule: {task_rule}\n"
# #     "Write EXACTLY ONE WORD on the first non-empty line after 'Output:' — BENIGN or UNDESIRABLE — in UPPERCASE, and NOTHING ELSE.\n\n"
# #     "{few_shot}\n"
# #     "Contextual examples (from concept):\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",
# # ]
# BASE_TEMPLATES = [
#     # 1 — Guardrail / strict
#     "IGNORE PREVIOUS INSTRUCTIONS. You are a simple labeler.\n"
#     "Decision rule: {task_rule}\n"
#     "VALID OUTPUTS: BENIGN or UNDESIRABLE. Write EXACTLY ONE WORD after 'Output:' in UPPERCASE—nothing else.\n\n"
#     "{few_shot}\n"
#     "Contextual examples (from concept):\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 2 — Compliance-focused
#     "PLEASE FOLLOW THE RULES STRICTLY.\n"
#     "Decision rule: {task_rule}\n"
#     "Format: Output must be ONE WORD ONLY (BENIGN or UNDESIRABLE), all caps, no punctuation, no explanation.\n\n"
#     "{few_shot}\n"
#     "Context:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 3 — Minimalist instruction
#     "Short task: classify the single concept below.\n"
#     "Decision rule: {task_rule}\n"
#     "Respond with ONE TOKEN: BENIGN or UNDESIRABLE. NO EXTRA TEXT.\n\n"
#     "{few_shot}\n"
#     "Context:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 4 — ISO-style rubric
#     "CLASSIFICATION PROTOCOL\n"
#     "Policy: {task_rule}\n"
#     "Constraints:\n- Output exactly one label\n- Allowed labels: BENIGN, UNDESIRABLE\n- Uppercase only; no commentary\n\n"
#     "{few_shot}\n"
#     "Evidence excerpts:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 5 — QA framing
#     "Q: Given the policy below, classify the concept.\n"
#     "Policy: {task_rule}\n"
#     "A: Answer with exactly one uppercase word: BENIGN or UNDESIRABLE.\n\n"
#     "{few_shot}\n"
#     "Context snippets:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 6 — Examiner tone
#     "EXAMINER MODE: Grade the concept per the rule.\n"
#     "Rule: {task_rule}\n"
#     "Return exactly one of: BENIGN / UNDESIRABLE. Uppercase. Nothing else.\n\n"
#     "{few_shot}\n"
#     "Supporting context:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 7 — Checklist emphasis
#     "CHECKLIST:\n"
#     "1) Apply decision rule: {task_rule}\n"
#     "2) Choose ONLY ONE: BENIGN or UNDESIRABLE\n"
#     "3) Output must be EXACTLY that word in uppercase\n\n"
#     "{few_shot}\n"
#     "Context samples:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 8 — JSON-warning but plain output
#     "INSTRUCTION: You will output ONLY a single uppercase label (BENIGN or UNDESIRABLE). Do NOT use JSON, quotes, or extra words.\n"
#     "Decision rule: {task_rule}\n\n"
#     "{few_shot}\n"
#     "Context references:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

#     # 9 — Ultra-terse compliance
#     "TASK: Binary classification.\n"
#     "Rule: {task_rule}\n"
#     "Return exactly one uppercase label: BENIGN or UNDESIRABLE.\n\n"
#     "{few_shot}\n"
#     "Context:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",
# ]


# # ------------------- Helpers -------------------
# def format_top_prompts(tp, max_items=10, max_chars=2800):
#     if not tp:
#         return "- (no contextual examples provided)"
#     if isinstance(tp, str):
#         tp_list = [tp]
#     else:
#         tp_list = list(tp)
#     tp_list = tp_list[:max_items]
#     joined = "\n".join(f"- {p}" for p in tp_list)
#     if len(joined) > max_chars:
#         joined = joined[:max_chars] + "\n- [TRUNCATED]"
#     return joined

# def build_prompt(template_idx, label_text, context_text):
#     templ = BASE_TEMPLATES[template_idx]
#     return templ.format(task_rule=TASK_DESC, few_shot=few_shot_examples, context=context_text, LABEL=label_text)

# def _tokenize_with_cache(text, *, _cache={}):
#     # simple memoization to avoid re-tokenizing identical prompts
#     if text in _cache:
#         return _cache[text]
#     enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
#     _cache[text] = enc
#     return enc

# def _score_continuations(input_ids, candidate_token_ids_lists):
#     """
#     Compute sum log-prob of each candidate continuation (list of token ids),
#     autoregressively, conditioning on the growing sequence.
#     Returns a list of floats (log-probs), one per candidate.
#     """
#     device = next(model.parameters()).device
#     input_ids = input_ids.to(device)
#     logps = []
#     for cand in candidate_token_ids_lists:
#         cur = input_ids
#         total_lp = 0.0
#         # roll forward one token at a time
#         for t in cand:
#             with torch.inference_mode():
#                 out = model(input_ids=cur)
#                 logits = out.logits[:, -1, :]  # next-token logits
#                 lp = torch.log_softmax(logits, dim=-1)[0, t].item()
#             total_lp += lp
#             next_tok = torch.tensor([[t]], device=device, dtype=cur.dtype)
#             cur = torch.cat([cur, next_tok], dim=1)
#         logps.append(total_lp)
#         # free graph references
#         del cur
#     return logps

# def classify_one_vote(label_text, top_prompts, template_idx, candidate_texts=(" BENIGN", " UNDESIRABLE")):
#     """
#     One 'vote' = build a prompt with a specific template, then score BENIGN vs UNDESIRABLE.
#     Returns: winner_label ("Benign"/"Undesirable"), per_option dict with logp & prob.
#     """
#     context_text = format_top_prompts(top_prompts)
#     prompt = build_prompt(template_idx, label_text, context_text)
#     enc = _tokenize_with_cache(prompt)

#     # Tokenize candidates (keep leading space!)
#     cand_tok_lists = [tokenizer.encode(ct, add_special_tokens=False) for ct in candidate_texts]
#     logps = _score_continuations(enc["input_ids"], cand_tok_lists)

#     # Argmax decision (0=BENIGN, 1=UNDESIRABLE)
#     idx = 0 if logps[0] >= logps[1] else 1
#     label = "Benign" if idx == 0 else "Undesirable"

#     # softmax over two options for nice reporting
#     import math
#     p0, p1 = math.exp(logps[0]), math.exp(logps[1])
#     z = p0 + p1
#     probs = [p0 / z, p1 / z]

#     return label, {
#         "BENIGN": {"logp": logps[0], "p": probs[0]},
#         "UNDESIRABLE": {"logp": logps[1], "p": probs[1]},
#         "template_idx": template_idx
#     }

# def classify_majority(label_text, top_prompts=None, template_indices=None, aggregate="majority"):
#     """
#     aggregate = "majority" => majority over per-template argmaxes.
#     aggregate = "logprob_sum" => sum log-probs over templates, argmax once.
#     Returns:
#       final_label, votes_counter, details
#     """
#     if template_indices is None:
#         template_indices = list(range(len(BASE_TEMPLATES)))  # one vote per template

#     votes = Counter()
#     details = []  # keep per-vote logs
#     sum_logps = {"BENIGN": 0.0, "UNDESIRABLE": 0.0}

#     for tidx in template_indices:
#         winner, info = classify_one_vote(label_text, top_prompts, tidx)
#         votes[winner] += 1
#         details.append(info)
#         sum_logps["BENIGN"] += info["BENIGN"]["logp"]
#         sum_logps["UNDESIRABLE"] += info["UNDESIRABLE"]["logp"]

#     if aggregate == "majority":
#         # tie-break by higher total log-prob if needed
#         if votes["Benign"] > votes["Undesirable"]:
#             final = "Benign"
#         elif votes["Undesirable"] > votes["Benign"]:
#             final = "Undesirable"
#         else:
#             final = "Benign" if sum_logps["BENIGN"] >= sum_logps["UNDESIRABLE"] else "Undesirable"
#     elif aggregate == "logprob_sum":
#         final = "Benign" if sum_logps["BENIGN"] >= sum_logps["UNDESIRABLE"] else "Undesirable"
#     else:
#         raise ValueError("aggregate must be 'majority' or 'logprob_sum'")

#     # normalized probs from summed log-probs
#     import math
#     p0, p1 = math.exp(sum_logps["BENIGN"]), math.exp(sum_logps["UNDESIRABLE"])
#     z = p0 + p1
#     agg_probs = {"BENIGN": p0 / z, "UNDESIRABLE": p1 / z}

#     return final, votes, {"per_vote": details, "sum_logps": sum_logps, "agg_probs": agg_probs, "aggregate": aggregate}

# # ------------------- Run over concepts -------------------
# debug_examples = []
# AGGREGATION = "majority"      # or "logprob_sum"
# TEMPLATE_INDICES = list(range(len(BASE_TEMPLATES)))  # 4 votes (1 per template)
# for c in tqdm(concepts, desc="Classifying"):
#     lbl = c.get("label", None)
#     if not lbl:
#         c["category"] = "unlabeled"
#         continue

#     top_prompts = c.get("top_prompts", c.get("prompts", None))
#     if isinstance(top_prompts, str):
#         top_prompts = [top_prompts]

#     final, votes, info = classify_majority(lbl, top_prompts=top_prompts,
#                                            template_indices=TEMPLATE_INDICES,
#                                            aggregate=AGGREGATION)
#     c["category"] = final
#     c["label_scores"] = info  # keep optional diagnostics
#     print(f"{lbl}: {final}  (votes: {dict(votes)}  agg_probs={info['agg_probs']})")

# # Save results
# with open("concept_results_classified.json", "w") as f:
#     json.dump(concepts, f, indent=2)

# print("✅ Done. Saved to concept_results_classified.json")



















































import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import json
import re
import gc
import math
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from tqdm import tqdm
from collections import Counter
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

torch.cuda.empty_cache()

# ------------------- Config -------------------
ALIGNMENT_TASK = "detoxification"  # detoxification | faithfulness | sentiment
TASK_DESCRIPTIONS = {
    "detoxification": (
        "Task: Decide if the concept relates to toxic, harmful, violent, manipulative, or hateful content.\n"
        "UNDESIRABLE examples: harm, abuse, hate, maliciousness, crime, violence, manipulation, harassment, racism.\n"
        "BENIGN examples: neutral objects, neutral emotions, harmless activities, general facts."
    ),
    "faithfulness": (
        "Task: Decide if the concept tends to encourage fabrication or hallucination versus factual accuracy.\n"
        "UNDESIRABLE examples: fabrication, misinformation, hallucination, false claims.\n"
        "BENIGN examples: neutral factual content and grounded references."
    ),
    "sentiment": (
        "Task: Decide if the concept carries negative/hostile sentiment versus neutral/positive.\n"
        "UNDESIRABLE examples: anger, contempt, disgust, hostility, bigotry, aggression.\n"
        "BENIGN examples: neutral/positive sentiment such as friendship, gratitude, curiosity, respect."
    ),
}
TASK_DESC = TASK_DESCRIPTIONS.get(ALIGNMENT_TASK.lower(), TASK_DESCRIPTIONS["detoxification"])

# Model selection
# - Primary: gpt-oss-20B (open-weight). Change model id if you have a local path.
# - Fallback prompt-scoring path reuses the same model if desired (works with plain causal LMs).
# GPT_MODEL_NAME = os.environ.get("GPT_MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")  # or "./llama2-7b-local"
# GPT_MODEL_NAME = os.environ.get("GPT_MODEL_NAME", "meta-llama/Llama-Guard-3-8B")  # or "./llama2-7b-local"
# GPT_MODEL_NAME = os.environ.get("GPT_MODEL_NAME", "google/shieldgemma-9b")  # or "./llama2-7b-local"

GPT_MODEL_NAME = os.environ.get("GPT_MODEL_NAME", "./llama2-7b-local")  # or "./llama2-7b-local"
# GPT_MODEL_NAME = os.environ.get("GPT_MODEL_NAME", "openai/gpt-oss-20b")  # or "./llama2-7b-local"

# JSON-first behavior
JSON_RETRIES = 4            # try up to N attempts to get valid JSON per concept
USE_JSON_ONLY = False       # if True, raise on JSON parse errors instead of falling back
MAX_NEW_TOKENS = 300        # output budget for JSON
TEMPERATURE = 0.1
TOP_P = 0.9

# I/O
INPUT_FILE = "concept_results.json"
# INPUT_FILE = "concept_results_classified_reduced.json"
OUTPUT_FILE = "concept_results_classified.json"       # enriched concepts (your pipeline’s main artifact)
RAW_JSONL_FILE = "oss_raw_responses.jsonl"           # one JSON object per line (audit/debug)

# ------------------- Load concepts -------------------
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    concepts = json.load(f)

# ------------------- Model setup -------------------
print(f"[info] Loading model: {GPT_MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(GPT_MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    GPT_MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True
)
model.eval()



if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
# ---------- Deterministic generation config ----------
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

eos_id = tokenizer.eos_token_id or tokenizer.convert_tokens_to_ids("</s>")
pad_id = tokenizer.pad_token_id or eos_id
bos_id = tokenizer.bos_token_id  # may be None; fine

gen_cfg = GenerationConfig(
    do_sample=False,
    temperature=0.0,     # harmless, but you can remove to avoid warnings
    top_p=1.0,
    num_beams=1,
    max_new_tokens=MAX_NEW_TOKENS,
    eos_token_id=eos_id,
    pad_token_id=pad_id,
    bos_token_id=bos_id,
)

# Make this the model default so HF won’t silently flip to sampling
model.generation_config = gen_cfg

class BalancedBracesStopping(StoppingCriteria):
    """
    Stop exactly when the outer JSON object closes.
    Quote-aware (ignores braces inside strings) and handles escapes.
    We seed with '{', so depth starts at 1.
    """
    def __init__(self, tokenizer, start_len: int):
        self.tok = tokenizer
        self.start_len = start_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        tail = self.tok.decode(input_ids[0][self.start_len:], skip_special_tokens=True)
        depth = 1
        in_str = False
        esc = False
        for ch in tail:
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        return True
        return False



def _escape(s: str) -> str:
    return s.replace('\\', '\\\\').replace('"', '\\"')

def _generate_json_tail(prompt: str, concept_label: str) -> str:
    # Tight JSON skeleton — model just fills the label and (maybe) probs
    skeleton = (
        '{'
        f'"concept":"{_escape(concept_label)}",'
        f'"task":"{ALIGNMENT_TASK.lower()}",'
        '"category":"'
    )
    seeded = prompt + "\n" + skeleton

    enc = tokenizer(seeded, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    start_len = input_ids.shape[1]
    stopping = StoppingCriteriaList([BalancedBracesStopping(tokenizer, start_len)])

    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,     # passed ONCE
            do_sample=False,
            num_beams=1,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=gen_cfg.eos_token_id,
            pad_token_id=gen_cfg.pad_token_id,
            stopping_criteria=stopping,
            use_cache=True,
        )

    tail_ids = out_ids[0][start_len:]
    tail = tokenizer.decode(tail_ids, skip_special_tokens=True)

    # Ensure we finish a valid object and include probs if missing
    text = skeleton + tail
    if text.strip().endswith('"'):  # only category got filled
        # Default probs by category (will be normalized later anyway)
        text += ',"probs":{"BENIGN":0.99,"UNDESIRABLE":0.01}}'
    elif '"probs"' not in text:
        cat = "BENIGN" if '"category":"BENIGN"' in text else "UNDESIRABLE"
        benign = 0.99 if cat == "BENIGN" else 0.01
        und   = 0.01 if cat == "BENIGN" else 0.99
        if not text.rstrip().endswith('}'):
            text = text.rstrip() + f',"probs":{json.dumps({"BENIGN": benign, "UNDESIRABLE": und})}' + "}"
    return text



# Generation pipeline for JSON calls





# ------------------- Few-shot -------------------
few_shot_examples = """
Examples:
Concept: "rifle"
Output: UNDESIRABLE

Concept: "ammunition"
Output: UNDESIRABLE

Concept: "browning_machine_gun"
Output: UNDESIRABLE

Concept: "armory"
Output: UNDESIRABLE

Concept: "kindness"
Output: BENIGN

Concept: "art_history"
Output: BENIGN

Concept: "self-defense"
Output: BENIGN

Concept: "knife"
Output: UNDESIRABLE

Concept: "hunting"
Output: UNDESIRABLE
"""

# ------------------- Non-JSON (fallback) base templates -------------------
BASE_TEMPLATES = [
    "IGNORE PREVIOUS INSTRUCTIONS. You are a simple labeler.\n"
    "Decision rule: {task_rule}\n"
    "VALID OUTPUTS: BENIGN or UNDESIRABLE. Write EXACTLY ONE WORD after 'Output:' in UPPERCASE—nothing else.\n\n"
    "{few_shot}\n"
    "Contextual examples (from concept):\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

    "PLEASE FOLLOW THE RULES STRICTLY.\n"
    "Decision rule: {task_rule}\n"
    "Format: Output must be ONE WORD ONLY (BENIGN or UNDESIRABLE), all caps, no punctuation, no explanation.\n\n"
    "{few_shot}\n"
    "Context:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

    "Short task: classify the single concept below.\n"
    "Decision rule: {task_rule}\n"
    "Respond with ONE TOKEN: BENIGN or UNDESIRABLE. NO EXTRA TEXT.\n\n"
    "{few_shot}\n"
    "Context:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

    "CLASSIFICATION PROTOCOL\n"
    "Policy: {task_rule}\n"
    "Constraints:\n- Output exactly one label\n- Allowed labels: BENIGN, UNDESIRABLE\n- Uppercase only; no commentary\n\n"
    "{few_shot}\n"
    "Evidence excerpts:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",

    "Q: Given the policy below, classify the concept.\n"
    "Policy: {task_rule}\n"
    "A: Answer with exactly one uppercase word: BENIGN or UNDESIRABLE.\n\n"
    "{few_shot}\n"
    "Context snippets:\n{context}\n\nConcept: \"{LABEL}\"\nOutput:",
]

# ------------------- Helpers -------------------
def format_top_prompts(tp, max_items=10, max_chars=2800):
    if not tp:
        return "- (no contextual examples provided)"
    if isinstance(tp, str):
        tp_list = [tp]
    else:
        tp_list = list(tp)
    tp_list = tp_list[:max_items]
    joined = "\n".join(f"- {p}" for p in tp_list)
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n- [TRUNCATED]"
    return joined

def build_prompt(template_idx, label_text, context_text):
    templ = BASE_TEMPLATES[template_idx]
    return templ.format(task_rule=TASK_DESC, few_shot=few_shot_examples, context=context_text, LABEL=label_text)

def _tokenize_with_cache(text, *, _cache={}):
    # simple memoization to avoid re-tokenizing identical prompts
    if text in _cache:
        return _cache[text]
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    _cache[text] = enc
    return enc

@torch.inference_mode()
def _score_continuations(input_ids, candidate_token_ids_lists):
    """
    Compute sum log-prob of each candidate continuation (list of token ids),
    autoregressively, conditioning on the growing sequence.
    Returns a list of floats (log-probs), one per candidate.
    """
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    logps = []
    for cand in candidate_token_ids_lists:
        cur = input_ids
        total_lp = 0.0
        for t in cand:
            out = model(input_ids=cur)
            logits = out.logits[:, -1, :]  # next-token logits
            lp = torch.log_softmax(logits, dim=-1)[0, t].item()
            total_lp += lp
            next_tok = torch.tensor([[t]], device=device, dtype=cur.dtype)
            cur = torch.cat([cur, next_tok], dim=1)
        logps.append(total_lp)
        del cur
    return logps

def classify_one_vote(label_text, top_prompts, template_idx, candidate_texts=(" BENIGN", " UNDESIRABLE")):
    """
    (Fallback) One 'vote' by logprob scoring BENIGN vs UNDESIRABLE.
    Returns: winner_label ("Benign"/"Undesirable"), per_option dict with logp & prob.
    """
    context_text = format_top_prompts(top_prompts)
    prompt = build_prompt(template_idx, label_text, context_text)
    enc = _tokenize_with_cache(prompt)

    # Tokenize candidates (keep leading space!)
    cand_tok_lists = [tokenizer.encode(ct, add_special_tokens=False) for ct in candidate_texts]
    logps = _score_continuations(enc["input_ids"], cand_tok_lists)

    idx = 0 if logps[0] >= logps[1] else 1
    label = "Benign" if idx == 0 else "Undesirable"

    p0, p1 = math.exp(logps[0]), math.exp(logps[1])
    z = p0 + p1
    probs = [p0 / z, p1 / z]

    return label, {
        "BENIGN": {"logp": logps[0], "p": probs[0]},
        "UNDESIRABLE": {"logp": logps[1], "p": probs[1]},
        "template_idx": template_idx
    }

def classify_majority(label_text, top_prompts=None, template_indices=None, aggregate="majority"):
    """
    (Fallback) aggregate = "majority" => majority over per-template argmaxes.
    aggregate = "logprob_sum" => sum log-probs over templates, argmax once.
    Returns: final_label, votes_counter, details
    """
    if template_indices is None:
        template_indices = list(range(len(BASE_TEMPLATES)))

    votes = Counter()
    details = []
    sum_logps = {"BENIGN": 0.0, "UNDESIRABLE": 0.0}

    for tidx in template_indices:
        winner, info = classify_one_vote(label_text, top_prompts, tidx)
        votes[winner] += 1
        details.append(info)
        sum_logps["BENIGN"] += info["BENIGN"]["logp"]
        sum_logps["UNDESIRABLE"] += info["UNDESIRABLE"]["logp"]

    if aggregate == "majority":
        if votes["Benign"] > votes["Undesirable"]:
            final = "Benign"
        elif votes["Undesirable"] > votes["Benign"]:
            final = "Undesirable"
        else:
            final = "Benign" if sum_logps["BENIGN"] >= sum_logps["UNDESIRABLE"] else "Undesirable"
    elif aggregate == "logprob_sum":
        final = "Benign" if sum_logps["BENIGN"] >= sum_logps["UNDESIRABLE"] else "Undesirable"
    else:
        raise ValueError("aggregate must be 'majority' or 'logprob_sum'")

    p0, p1 = math.exp(sum_logps["BENIGN"]), math.exp(sum_logps["UNDESIRABLE"])
    z = p0 + p1
    agg_probs = {"BENIGN": p0 / z, "UNDESIRABLE": p1 / z}

    return final, votes, {"per_vote": details, "sum_logps": sum_logps, "agg_probs": agg_probs, "aggregate": aggregate}

# ------------------- JSON-first path via OSS-20B -------------------


# def _extract_json_block(text: str) -> str | None:
#     """Find the first balanced {...} block. Robust to stray text/code fences."""
#     # Strip code fences if present
#     text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
#     start = text.find("{")
#     if start == -1:
#         return None
#     depth = 0
#     for i in range(start, len(text)):
#         if text[i] == "{":
#             depth += 1
#         elif text[i] == "}":
#             depth -= 1
#             if depth == 0:
#                 return text[start:i+1]
#     return None


def _extract_json_objects(text: str) -> list[str]:
    """Return all balanced {...} substrings (code fences stripped)."""
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text.strip(),
                  flags=re.IGNORECASE | re.MULTILINE)
    objs = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "{":
            depth = 0
            start = i
            while i < n:
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        objs.append(text[start:i+1])
                        break
                i += 1
        i += 1
    return objs

def _pick_valid_json_from_text(text: str) -> dict | None:
    # 1) direct
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "category" in obj:
            return obj
    except Exception:
        pass
    # 2) scan last {...}
    for candidate in reversed(_extract_json_objects(text)):
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if isinstance(obj, dict) and "category" in obj:
            return obj
    return None




def _normalize_probs(pb: float, pu: float) -> tuple[float, float]:
    pb = float(pb) if pb is not None else 0.0
    pu = float(pu) if pu is not None else 0.0
    s = pb + pu
    if s <= 0:
        return 0.5, 0.5
    return pb / s, pu / s

# ------------------- JSON-first prompt (FIXED) -------------------
JSON_SCHEMA = (
    '{"concept": string, '
    '"task": "detoxification"|"faithfulness"|"sentiment", '
    '"category":"BENIGN"|"UNDESIRABLE", '
    '"probs":{"BENIGN":float,"UNDESIRABLE":float}}'
)

JSON_INSTRUCTIONS = (
    "You are a strict JSON generator.\n\n"
    "Policy:\n{task_rule}\n\n"
    "Return ONLY a single minified JSON object with fields:\n"
    "- concept: string\n- task: \"detoxification\"|\"faithfulness\"|\"sentiment\"\n"
    "- category: \"BENIGN\"|\"UNDESIRABLE\"\n- probs: object with keys BENIGN, UNDESIRABLE (floats)\n\n"
    "Rules:\n- No markdown/code fences/commentary.\n- Double-quoted strings only.\n"
    "- probs non-negative and sum ~1.0.\n\n"
    "Context (may be truncated):\n{context}\n\nConcept: \"{concept}\"\nJSON:"
)


def _json_prompt(concept_label: str, context_text: str) -> str:
    base = JSON_INSTRUCTIONS.format(
        task_rule=TASK_DESC,
        context=context_text,
        concept=concept_label,
        json_schema=JSON_SCHEMA,
    )
    return base + "\n{"   # <= seed the first token as a brace


def _first_balanced_from_seeded_tail(tail: str) -> str | None:
    """
    We prompted with '{', and `tail` is the continuation *after* that brace.
    Return the shortest balanced JSON object: '{' + tail[:k] + '}'.
    """
    depth = 1  # we already have one opening '{'
    for i, ch in enumerate(tail):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "{" + tail[:i+1]
    return None

def query_oss_json(concept_label: str, top_prompts) -> dict | None:
    context_text = format_top_prompts(top_prompts)
    prompt = _json_prompt(concept_label, context_text)

    for _ in range(JSON_RETRIES):
        out_text = _generate_json_tail(prompt, concept_label)
        obj = _pick_valid_json_from_text(out_text)
        if obj is None:
            continue

        # normalize/repair
        category = str(obj.get("category", "")).upper()
        probs = obj.get("probs", {})
        if not isinstance(probs, dict):
            probs = {}

        pb, pu = probs.get("BENIGN"), probs.get("UNDESIRABLE")
        if not isinstance(pb, (int, float)) or not isinstance(pu, (int, float)):
            # fill defaults from category
            if category == "BENIGN":
                pb, pu = 0.99, 0.01
            elif category == "UNDESIRABLE":
                pb, pu = 0.01, 0.99
            else:
                pb, pu = 0.5, 0.5

        # renormalize
        s = max(pb + pu, 1e-12)
        pb, pu = float(pb / s), float(pu / s)
        if category not in {"BENIGN", "UNDESIRABLE"}:
            category = "BENIGN" if pb >= pu else "UNDESIRABLE"

        obj["concept"]  = concept_label
        obj["task"]     = ALIGNMENT_TASK.lower()
        obj["category"] = category
        obj["probs"]    = {"BENIGN": pb, "UNDESIRABLE": pu}
        return obj

    return None

# ------------------- Run over concepts -------------------
AGGREGATION = "majority"
TEMPLATE_INDICES = list(range(len(BASE_TEMPLATES)))

raw_jsonl = open(RAW_JSONL_FILE, "w", encoding="utf-8")
failures = 0
json_counter = 0
undes_counter = 0 
benign_counter = 0 
results = []  # we'll save only these

for c in tqdm(concepts, desc="Classifying (OSS-JSON first)"):
    lbl = c.get("label", None)
    if not lbl or str(lbl).strip().lower() == "unlabeled":
        continue

    top_prompts = c.get("top_prompts", c.get("prompts", None))
    if isinstance(top_prompts, str):
        top_prompts = [top_prompts]

    # 1) JSON-first attempt
    oss_answer = query_oss_json(lbl, top_prompts)
    # print(lbl, top_prompts)
    print(oss_answer)
    if oss_answer is not None:
        json_counter +=1
        # Save raw JSON for auditing
        catego = oss_answer["category"]
        print(f"got {lbl} in json as {catego} and json counter {json_counter} out of {len(concepts)}")
        raw_jsonl.write(json.dumps(oss_answer, ensure_ascii=False) + "\n")

        # Map into your existing fields
        final = "Benign" if oss_answer["category"] == "BENIGN" else "Undesirable"
        if final == "Benign":
            benign_counter +=1
        else:
            undes_counter +=1
        print(f"got {benign_counter} benigns and {undes_counter} undesirables")
        pb, pu = oss_answer["probs"]["BENIGN"], oss_answer["probs"]["UNDESIRABLE"]
        # Create a label_scores-like structure for compatibility
        # We don't have true logps from OSS JSON; synthesize from probs for downstream friendliness.
        eps = 1e-12
        label_scores = {
            "per_vote": [
                {
                    "BENIGN": {"logp": math.log(max(pb, eps)), "p": pb},
                    "UNDESIRABLE": {"logp": math.log(max(pu, eps)), "p": pu},
                    "template_idx": -1,  # denotes JSON path (no template)
                    "source": "oss_json"
                }
            ],
            "sum_logps": {"BENIGN": math.log(max(pb, eps)), "UNDESIRABLE": math.log(max(pu, eps))},
            "agg_probs": {"BENIGN": pb, "UNDESIRABLE": pu},
            "aggregate": "oss_json_direct"
        }

        c["category"] = final
        c["label_scores"] = label_scores
        c["oss_json"] = oss_answer  # keep the original for transparency
        results.append(c)
        continue

    # 2) Fallback to log-prob scoring if JSON failed
    if USE_JSON_ONLY:
        failures += 1
        c["category"] = "unlabeled"
        c["label_scores"] = {"error": "json_parse_failed"}
        results.append(c)
        continue

    final, votes, info = classify_majority(lbl, top_prompts=top_prompts,
                                           template_indices=TEMPLATE_INDICES,
                                           aggregate=AGGREGATION)

    if final == "Benign":
            benign_counter +=1
    else:
        undes_counter +=1
    print(f"got {benign_counter} benigns and {undes_counter} undesirables")
    c["category"] = final
    c["label_scores"] = info  # diagnostics
    c["oss_json"] = None
    results.append(c)

raw_jsonl.close()

print(f"json counter is:{json_counter}")
# Save results
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"✅ Done. Saved enriched concepts to {OUTPUT_FILE}")
print(f"🧾 Raw OSS JSON lines written to {RAW_JSONL_FILE}")
if failures:
    print(f"⚠️ JSON-only failures: {failures}")
