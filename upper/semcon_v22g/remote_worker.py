"""Runs in the existing server environment via SSH, without installing a service."""

import base64
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

BASE = Path.home() / "conspace/third_party/models/Qwen3-VL-30B-A3B-Instruct"
LORA = Path.home() / "semcon_open_runs/v2_1_fine/brain/best_lora"


def probe(gpus):
    index = json.loads((BASE / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    required = [BASE / f for f in (*shards, "config.json", "tokenizer.json", "preprocessor_config.json")]
    required += [LORA / "adapter_config.json", LORA / "adapter_model.safetensors"]
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(str(path))
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    cards = {i: {"free_mib": int(free), "utilization_pct": usage}
             for i, free, usage in (row.split(", ") for row in rows.splitlines())}
    missing = set(gpus).difference(cards)
    if missing:
        raise ValueError(f"No such GPU: {sorted(missing)}")
    # Single-card budget from v22g README. For sharding use 34 GiB plus workspace per GPU.
    need = (64 if len(gpus) == 1 else 36) * 1024
    return dict(model=str(BASE), adapter=str(LORA), shards=len(shards),
                gpus={g: cards[g] for g in gpus}, required_mib_per_gpu=need,
                enough_memory=all(cards[g]["free_mib"] >= need for g in gpus))


def serve(gpu_ids, mode, send):
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu_ids, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
                      PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    from bridge import Qwen
    from PIL import Image

    gpus = gpu_ids.split(",")
    report = probe(gpus)
    if mode == "probe":
        send(result=report)
        return
    if not report["enough_memory"]:
        raise RuntimeError(f"Insufficient free GPU memory for v22g: {report}")

    requests = queue.Queue()

    def listen():
        # A lost SSH link must also release the GPU during model loading or generation.
        for line in sys.stdin.buffer:
            requests.put(line)
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    placement = {} if len(gpus) == 1 else dict(device_map="auto", max_memory={0: "34GiB", 1: "34GiB"})
    brain = Qwen(str(BASE), adapter=str(LORA), **placement)
    if not brain.adapter or not hasattr(brain.m, "disable_adapter"):
        raise RuntimeError("v22g requires a switchable Brain LoRA")
    send(result={"ready": True})
    while True:
        request = json.loads(requests.get())
        images = [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in request["images"]]
        try:
            result = brain.ask(request["system"], request["user"], images,
                               native=request["native"], limit=request["limit"])
            send(result=result)
        except ValueError as exc:
            send(invalid=str(exc))


if __name__ == "__main__":
    # Reserve stdout exclusively for JSON, even when model libraries print progress.
    output = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def reply(**message):
        print(json.dumps(message, allow_nan=False), file=output, flush=True)

    try:
        serve(sys.argv[1], sys.argv[2], reply)
    except Exception as exc:
        reply(error=f"{type(exc).__name__}: {exc}")
        os._exit(1)
