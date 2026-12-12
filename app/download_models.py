"""Download the weights SLM Lens needs from Hugging Face into app/backend/models/.

  python app/download_models.py

"base" = the pretrained model (epoch 11), "finetuned" = the released DPO model.
"""
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "isthatme/slm-125m-legal-instruct"
FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json"]
OUT = Path(__file__).parent / "backend" / "models"

for name, sub in (("base", "pretrained/"), ("finetuned", "")):
    snap = Path(snapshot_download(REPO, allow_patterns=[sub + f for f in FILES]))
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copyfile(snap / sub / f, dest / f)
    print("ready:", dest)
