import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ..patchers.llama_patch import patch_llama_attention
from ..patchers.qwen_patch import patch_qwen_attention


def make_needle_prompt(ctx_len: int, needle: str, pos: str = "middle"):
    tokens = " ".join(["lorem"] * (ctx_len // 2))
    if pos == "start":
        text = needle + " " + tokens
    elif pos == "end":
        text = tokens + " " + needle
    else:
        text = tokens[: len(tokens) // 2] + " " + needle + " " + tokens[len(tokens) // 2 :]
    query = "In the long text above, repeat EXACTLY the KEY after 'NEEDLE:'.\nAnswer:"
    return text + "\n" + query


@torch.no_grad()
def run_needle(model_id, dtype="bfloat16", ctx_len=131072, device="cuda", use_llama=True):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=getattr(torch, dtype), device_map="auto"
    )
    if use_llama:
        mdl, _ = patch_llama_attention(mdl, dim_z=256)
    else:
        mdl, _ = patch_qwen_attention(mdl, dim_z=256)

    needle = "NEEDLE: QWERTY-SECRET-42"
    prompt = make_needle_prompt(ctx_len, needle, "middle")
    inputs = tok(prompt, return_tensors="pt").to(device)
    gen = mdl.generate(**inputs, max_new_tokens=8, do_sample=False)
    out = tok.decode(gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    hit = ("QWERTY-SECRET-42" in out)
    return {"hit": int(hit), "output": out[:128]}

