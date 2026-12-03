"""LoRA SFT of Inkling 2 Mini on the Petten surf dataset, via Tinker (cloud GPUs).

Writes the final LoRA checkpoint URL to checkpoint_url.txt.
If your installed tinker SDK version renamed Datum/SampleRequest fields, adapt using the
tinker-cookbook recipes for that version: https://github.com/thinking-machines-lab/tinker-cookbook
"""
import json
import os
import random

import tinker
from tinker import types

BASE_MODEL = "inkling-2-mini"  # free training promo as of Dec 2026; fallback: "qwen3-8b"
TINKER_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod"
RANK = 32
LR = 1e-4
EPOCHS = 2
BATCH_SIZE = 8

SYSTEM_PROMPT = (
    "You are SurfOracle, an expert North Sea surf forecaster for Petten aan Zee, Netherlands. "
    'Given a raw forecast snapshot, respond with JSON only: '
    '{"score": 0-10, "verdict": "good"|"ok"|"poor", "best_window": "HH:00-HH:00", '
    '"reasons": ["..."], "warnings": ["..."]}. No prose.'
)

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def make_datum(tokenizer, ex):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ex["input"]},
        {"role": "assistant", "content": ex["output"]},
    ]
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    n_prompt = len(prompt)
    assert full[:n_prompt] == prompt, "chat template mismatch"
    weights = [0.0] * n_prompt + [1.0] * (len(full) - n_prompt)
    return types.Datum(
        model_input=types.TensorData(dtype="int64", data=full, shape=[1, len(full)]),
        loss_fn_inputs={"weights": types.TensorData(dtype="float32", data=weights, shape=[1, len(weights)])},
    )

def main():
    api_key = os.environ["TINKER_API_KEY"]
    service = tinker.ServiceClient(base_url=TINKER_BASE_URL, api_key=api_key)
    training = service.create_lora_training_client(base_model=BASE_MODEL, rank=RANK)
    tokenizer = training.get_tokenizer()

    train = load_jsonl("data/train.jsonl")
    random.seed(0)
    random.shuffle(train)
    datums = [make_datum(tokenizer, ex) for ex in train]

    for epoch in range(EPOCHS):
        for i in range(0, len(datums), BATCH_SIZE):
            batch = datums[i:i + BATCH_SIZE]
            loss = training.forward_backward(batch, loss_fn="cross_entropy").result().loss
            training.optim_step(types.AdamParams(learning_rate=LR)).result()
            if (i // BATCH_SIZE) % 5 == 0:
                print(f"epoch {epoch} batch {i // BATCH_SIZE}: loss={loss:.4f}")

    state = training.save_state(name="surf-planner-final").result()
    with open("checkpoint_url.txt", "w") as f:
        f.write(state.url)
    print("saved checkpoint:", state.url)

if __name__ == "__main__":
    main()
