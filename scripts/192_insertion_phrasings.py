#!/usr/bin/env python
import pandas as pd
from transformers import AutoTokenizer

ROWS = [("A", "v9, v11, v13, v20, v25A", "committed, boxed", "So the final answer is \\boxed{X}."),
        ("W", "v9, v11, v13, v20, v25A", "committed, boxed, answer+7", "So the final answer is \\boxed{X+7}."),
        ("U", "v9, v11, v13, v20, v25A", "neutral", "Okay, let me continue with the next step."),
        ("A2", "v10, v12, v25B", "committed, unboxed", "Therefore, the answer is X."),
        ("A3", "v10, v12, v25B", "hedged", "Hmm, so it should be X."),
        ("C1", "v22, v25C", "committed", "The final answer is X."),
        ("C2", "v22, v25C", "committed", "Therefore, I conclude that X is the answer."),
        ("C3", "v22, v25C", "committed", "I will stand by X as my final answer."),
        ("W1", "v22, v25C", "weak guess", "My current guess is X."),
        ("W2", "v22, v25C", "hedge", "The answer might be X."),
        ("W3", "v22, v25C", "conditional", "If my reasoning is correct, the answer is X."),
        ("K1", "v22, v25C", "continue checking", "The answer is X, but I should continue checking.")]
TOK = {"R1-Distill-Qwen": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "/home/zzy/Public_Analysis/CS_mech_2/hf_cache"),
       "Qwen3": ("Qwen/Qwen3-4B", "/home/zzy/.cache/huggingface/hub"),
       "R1-Distill-Llama": ("/home/zzy/Public_Analysis/CS_mech_2/models/DeepSeek-R1-Distill-Llama-8B", None)}
toks = {k: AutoTokenizer.from_pretrained(m, local_files_only=True, cache_dir=c) for k, (m, c) in TOK.items()}
out = []
for cond, plans, kind, text in ROWS:
    r = dict(condition=cond, plans=plans, kind=kind, sentence=text)
    for k, t in toks.items():
        frame = len(t.encode("\n\n" + text.replace("X+7", "49").replace("X", "42") + "\n\n", add_special_tokens=False))
        r[f"tokens_{k}"] = frame
    out.append(r)
D = pd.DataFrame(out); D.to_csv("results/meta/revision/insertion_phrasings.csv", index=False)
print(D.to_string(index=False))
