"""Evaluate base vs. LoRA-fine-tuned Inkling 2 Mini on the held-out eval set.

Metrics:
- automatic: JSON parse rate, verdict agreement with the heuristic target
- LLM-as-judge: Mistral Small 4 (mistral-small-latest) scores base and tuned outputs 1-10
Writes eval_results.json.
"""
import json
import os
import re
import time

import tinker
try:
    from mistralai import Mistral
except ImportError:  # mistralai >= 3 moved the client
    from mistralai.client import Mistral
from tinker import types

from tml_renderers import chat, renderers

from train_tinker import BASE_MODEL, TINKER_BASE_URL, SYSTEM_PROMPT, load_jsonl, make_messages

def extract_json(text):
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj
    except json.JSONDecodeError:
        return None

def make_sampler(service, renderer, model_path=None):
    return service.create_sampling_client(base_model=BASE_MODEL, model_path=model_path)

def generation_prompt_tokens(renderer, messages):
    spans, _ = renderer.render_for_completion(messages)
    prompt_ids = []
    for span in spans:
        prompt_ids.extend(span.span.tokens)
    full = renderer.render_for_sft(messages + [chat.Message(
        content=chat.Text(text=""), author=chat.Author(kind=chat.AuthorKind.Model))])[0]
    full_ids = []
    for span in full.input_token_spans:
        full_ids.extend(span.span.tokens)
    header = full_ids[len(prompt_ids):len(prompt_ids) + 2]  # <|message_model|><|content_text|>
    return prompt_ids + header

def generate(sampling, renderer, user_input, max_tokens=400):
    messages = make_messages({"input": user_input, "output": ""})[:2]
    prompt_ids = generation_prompt_tokens(renderer, messages)
    prompt = types.ModelInput(chunks=[types.EncodedTextChunk(tokens=prompt_ids)])
    res = sampling.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=types.SamplingParams(
            max_tokens=max_tokens, temperature=0.0, stop=renderer.stop()
        ),
    ).result()
    text = renderer.tokenizer.decode(list(res.sequences[0].tokens))
    return text.split("<|end_message|>")[0].strip()

JUDGE_PROMPT = """You are an impartial judge evaluating two LLM outputs for a surf-forecast task at Petten aan Zee.

INPUT:
{input}

REFERENCE (heuristic) TARGET:
{target}

OUTPUT A (base model):
{out_a}

OUTPUT B (fine-tuned model):
{out_b}

Score each output 1-10 on: (1) valid JSON with the required keys, (2) verdict/score consistent with the reference and the raw numbers in the input, (3) reasons/warnings grounded in the data. An empty, truncated, or non-JSON output must score 1, never higher. Respond with JSON only:
{{"score_a": 1-10, "score_b": 1-10, "winner": "a"|"b"|"tie", "rationale": "one sentence"}}"""

def main():
    service = tinker.ServiceClient(base_url=TINKER_BASE_URL, api_key=os.environ["TINKER_API_KEY"])
    renderer = renderers.Inkling2()
    with open("checkpoint_url.txt") as f:
        ckpt = f.read().strip()

    base_sampler = make_sampler(service, renderer, model_path=None)
    tuned_sampler = make_sampler(service, renderer, model_path=ckpt)

    mistral = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    eval_set = load_jsonl("data/eval.jsonl")

    stats = {"base": {"parsed": 0, "verdict_match": 0, "judge_scores": []},
             "tuned": {"parsed": 0, "verdict_match": 0, "judge_scores": []},
             "judge_wins": {"base": 0, "tuned": 0, "tie": 0}}
    n = len(eval_set)

    for i, ex in enumerate(eval_set):
        target = json.loads(ex["output"])
        out_base = generate(base_sampler, renderer, ex["input"])
        out_tuned = generate(tuned_sampler, renderer, ex["input"])
        with open("/tmp/eval_raw.jsonl", "a", encoding="utf-8") as rf:
            rf.write(json.dumps({"i": i, "base": out_base, "tuned": out_tuned}) + "\n")
        p_base, p_tuned = extract_json(out_base), extract_json(out_tuned)
        if p_base:
            stats["base"]["parsed"] += 1
            stats["base"]["verdict_match"] += int(p_base.get("verdict") == target["verdict"])
        if p_tuned:
            stats["tuned"]["parsed"] += 1
            stats["tuned"]["verdict_match"] += int(p_tuned.get("verdict") == target["verdict"])

        judge_in = JUDGE_PROMPT.format(input=ex["input"], target=ex["output"],
                                       out_a=out_base, out_b=out_tuned)
        verdict = None
        for attempt in range(4):
            try:
                resp = mistral.chat.complete(
                    model="mistral-small-latest",
                    messages=[{"role": "user", "content": judge_in}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                verdict = json.loads(resp.choices[0].message.content)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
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
