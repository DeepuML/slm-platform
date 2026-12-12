"""Upload weights, datasets, code and results to Hugging Face (runs on Modal, next to the volume).

  set -a; source .env.local; set +a
  modal run publish_hf.py                 # creates/updates the repo as PRIVATE
  modal run publish_hf.py --public        # also makes it public

Code and results are taken from `git ls-files`, so ignored files (secrets, logs) are never sent.
"""
import json
import os
import subprocess
from pathlib import Path

import modal

import config

REPO = "isthatme/slm-125m-legal-instruct"
app = modal.App("slm-publish-hf")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0")
         .add_local_python_source("config"))


@app.function(image=image, volumes={config.DATA_ROOT: volume}, timeout=3600, memory=4096)
def publish(token: str, files: dict, public: bool) -> list:
    from huggingface_hub import CommitOperationAdd, HfApi

    volume.reload()
    api = HfApi(token=token)
    api.create_repo(REPO, private=True, exist_ok=True)
    root, ck = config.DATA_ROOT, config.CKPT_DIR
    ops = []

    def add(dest, src):
        ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=src))

    for prefix, d in (("", f"{ck}/rl/dpo/v2_b0.3_lr2"), ("sft/", f"{ck}/sft/run1/best"),
                      ("pretrained/", f"{ck}/continued_epoch11")):
        add(prefix + "model.safetensors", f"{d}/model.safetensors")
        for name in ("config.json", "generation_config.json"):
            j = json.load(open(f"{d}/{name}"))
            j.update(bos_token_id=0, eos_token_id=1, pad_token_id=2)   # match the tokenizer
            j.pop("_name_or_path", None)
            add(prefix + name, json.dumps(j, indent=2).encode())
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            add(prefix + name, f"{root}/tokenizer_sredhat/{name}")

    for split in ("train", "val", "eval"):
        add(f"data/sft/{split}.jsonl", f"{root}/sft_free/final_{split}.jsonl")
    for dest, src in (("v1_train", "pairs_train"), ("v1_test", "pairs_test"), ("v2_train", "v2/pairs_train")):
        add(f"data/preference/{dest}.jsonl", f"{root}/rl/{src}.jsonl")
    for dest, data in files.items():
        add(dest, data)

    api.create_commit(REPO, operations=ops, commit_message="Weights, datasets, code, results and model card")
    if public:
        api.update_repo_settings(REPO, private=False)
    return sorted(api.list_repo_files(REPO))


@app.local_entrypoint()
def main(public: bool = False):
    tracked = subprocess.check_output(["git", "ls-files"], text=True, encoding="utf-8").splitlines()
    files = {}
    for f in tracked:
        p = Path(f)
        if not p.is_file():
            continue
        if f == "docs/MODEL_CARD.md":
            files["README.md"] = p.read_bytes()
        elif f.startswith(("rl/", "reports/")):
            files["results/" + f.split("/", 1)[1]] = p.read_bytes()
        else:
            files["code/" + f] = p.read_bytes()
    assert "README.md" in files, "commit docs/MODEL_CARD.md first"
    for f in publish.remote(os.environ["HUGGINGFACE_TOKEN"].strip(), files, public):
        print(f)
    print(f"https://huggingface.co/{REPO} ({'public' if public else 'private'})")
