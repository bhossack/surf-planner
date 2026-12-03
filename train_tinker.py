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
from tml_renderers import chat, renderers

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"  # exact tinker_id from get_server_capabilities()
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

def make_messages(ex):
    K = chat.AuthorKind
    return [
        chat.Message(content=chat.Text(text=SYSTEM_PROMPT), author=chat.Author(kind=K.System)),
        chat.Message(content=chat.Text(text=ex["input"]), author=chat.Author(kind=K.User)),
        chat.Message(content=chat.Text(text=ex["output"]), author=chat.Author(kind=K.Model)),
    ]

def make_datum(renderer, ex):
    example = renderer.render_for_sft(make_messages(ex))[0]
    tokens = []
    for span in example.input_token_spans:
        tokens.extend(span.span.tokens)
    weights = [float(w) for w in example.per_token_loss_weight_unshifted]
    # next-token shift: input = tokens[:-1], targets = tokens[1:], weights = w[1:]
    return types.Datum(
        model_input=types.ModelInput(chunks=[types.EncodedTextChunk(tokens=tokens[:-1])]),
        loss_fn_inputs={
            "target_tokens": types.TensorData(dtype="int64", data=tokens[1:], shape=[len(tokens) - 1]),
            "weights": types.TensorData(dtype="float32", data=weights[1:], shape=[len(weights) - 1]),
        },
    )

def main():
    api_key = os.environ["TINKER_API_KEY"]
    service = tinker.ServiceClient(base_url=TINKER_BASE_URL, api_key=api_key)
    training = service.create_lora_training_client(base_model=BASE_MODEL, rank=RANK)
    renderer = renderers.Inkling2()

    train = load_jsonl("data/train.jsonl")
    random.seed(0)
    random.shuffle(train)
    datums = [make_datum(renderer, ex) for ex in train]

    for epoch in range(EPOCHS):
        for i in range(0, len(datums), BATCH_SIZE):
            batch = datums[i:i + BATCH_SIZE]
            out = training.forward_backward(batch, loss_fn="cross_entropy").result()
            loss = out.metrics.get("loss:sum", 0.0) / len(batch)
            training.optim_step(types.AdamParams(learning_rate=LR)).result()
            if (i // BATCH_SIZE) % 5 == 0:
                print(f"epoch {epoch} batch {i // BATCH_SIZE}: loss={loss:.4f}")

    training.save_state(name="surf-planner-final").result()
    state = training.save_weights_for_sampler(name="surf-planner-final").result()
    with open("checkpoint_url.txt", "w") as f:
        f.write(state.path)
    print("saved checkpoint:", state.path)

if __name__ == "__main__":
    main()
