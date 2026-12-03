"""Evaluate base vs. LoRA-fine-tuned Inkling 2 Mini on the held-out eval set.

Metrics:
- automatic: JSON parse rate, verdict agreement with the heuristic target
- LLM-as-judge: Mistral Small 4 (mistral-small-latest) scores base and tuned outputs 1-10
Writes eval_results.json.
"""
import json
import os
import re

import tinker
try:
    from mistralai import Mistral
except ImportError:  # mistralai >= 3 moved the client
    from mistralai.client import Mistral
from tinker import types

from train_tinker import BASE_MODEL, TINKER_BASE_URL, SYSTEM_PROMPT, load_jsonl

def extract_json(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

def make_sampler(service, tokenizer, model_path=None):
    return service.create_sampling_client(base_model=BASE_MODEL, model_path=model_path)

def generate(sampling, tokenizer, user_input, max_tokens=300):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    req = types.SampleRequest(
        prompt=types.TensorData(dtype="int64", data=prompt_ids, shape=[1, len(prompt_ids)]),
        sampling_params=types.SamplingParams(max_tokens=max_tokens, temperature=0.0),
    )
    res = sampling.sample(req).result()
    return tokenizer.decode(res.tokens)

JUDGE_PROMPT = """You are an impartial judge evaluating two LLM outputs for a surf-forecast task at Petten aan Zee.

INPUT:
{input}

REFERENCE (heuristic) TARGET:
{target}

OUTPUT A (base model):
{out_a}

OUTPUT B (fine-tuned model):
{out_b}

Score each output 1-10 on: (1) valid JSON with the required keys, (2) verdict/score consistent with the reference and the raw numbers in the input, (3) reasons/warnings grounded in the data. Respond with JSON only:
{{"score_a": 1-10, "score_b": 1-10, "winner": "a"|"b"|"tie", "rationale": "one sentence"}}"""

def main():
    service = tinker.ServiceClient(base_url=TINKER_BASE_URL, api_key=os.environ["TINKER_API_KEY"])
    training = service.create_lora_training_client(base_model=BASE_MODEL)
    tokenizer = training.get_tokenizer()
    with open("checkpoint_url.txt") as f:
        ckpt = f.read().strip()

    base_sampler = make_sampler(service, tokenizer, model_path=None)
    tuned_sampler = make_sampler(service, tokenizer, model_path=ckpt)

    mistral = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    eval_set = load_jsonl("data/eval.jsonl")

    stats = {"base": {"parsed": 0, "verdict_match": 0, "judge_scores": []},
             "tuned": {"parsed": 0, "verdict_match": 0, "judge_scores": []},
             "judge_wins": {"base": 0, "tuned": 0, "tie": 0}}
    n = len(eval_set)

    for i, ex in enumerate(eval_set):
        target = json.loads(ex["output"])
        out_base = generate(base_sampler, tokenizer, ex["input"])
        out_tuned = generate(tuned_sampler, tokenizer, ex["input"])
        p_base, p_tuned = extract_json(out_base), extract_json(out_tuned)
        if p_base:
            stats["base"]["parsed"] += 1
            stats["base"]["verdict_match"] += int(p_base.get("verdict") == target["verdict"])
        if p_tuned:
            stats["tuned"]["parsed"] += 1
            stats["tuned"]["verdict_match"] += int(p_tuned.get("verdict") == target["verdict"])

        judge_in = JUDGE_PROMPT.format(input=ex["input"], target=ex["output"],
                                       out_a=out_base, out_b=out_tuned)
        resp = mistral.chat.complete(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": judge_in}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        verdict = json.loads(resp.choices[0].message.content)
        stats["base"]["judge_scores"].append(verdict.get("score_a", 0))
        stats["tuned"]["judge_scores"].append(verdict.get("score_b", 0))
        w = verdict.get("winner", "tie")
        stats["judge_wins"][{"a": "base", "b": "tuned"}.get(w, "tie")] += 1
        print(f"[{i+1}/{n}] base={verdict.get('score_a')} tuned={verdict.get('score_b')} winner={w}")

    results = {
        "n_eval": n,
        "base": {
            "json_parse_rate": round(stats["base"]["parsed"] / n, 3),
            "verdict_agreement": round(stats["base"]["verdict_match"] / n, 3),
            "judge_score_mean": round(sum(stats["base"]["judge_scores"]) / n, 2),
        },
        "tuned": {
            "json_parse_rate": round(stats["tuned"]["parsed"] / n, 3),
            "verdict_agreement": round(stats["tuned"]["verdict_match"] / n, 3),
            "judge_score_mean": round(sum(stats["tuned"]["judge_scores"]) / n, 2),
        },
        "judge_wins": stats["judge_wins"],
    }
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
