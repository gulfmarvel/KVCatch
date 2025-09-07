import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM

with open("configs/models.yaml") as f:
    cfg = yaml.safe_load(f)

for k in cfg:
    m = cfg[k]["id"]
    try:
        print("Pulling", m)
        _ = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
        _ = AutoModelForCausalLM.from_pretrained(m, trust_remote_code=True)
        print("OK:", m)
    except Exception as e:
        print("WARN: failed to pull", m, "->", e)
        print("If this is a gated repo, set HUGGING_FACE_HUB_TOKEN and accept the model license.")
print("Done.")
