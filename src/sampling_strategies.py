"""
Sampling Strategies: Temperature, Top-k, and Top-p (Nucleus) Sampling
======================================================================

PART A - a from-scratch implementation of the three sampling strategies over
a raw probability distribution (toy vocabulary). Runs anywhere, no API key
or internet required.

PART B - integration with the real OpenAI API (chat.completions), showing
how temperature and top_p map onto OpenAI's API parameters, and how top-k
(not natively exposed) is applied via per-token logprobs.

Run:
    python3 sampling_strategies.py
"""

import math
import os
import numpy as np

np.set_printoptions(precision=4, suppress=True)

VOCAB = ["mat", "floor", "roof", "chair", "moon", "table", "sofa", "grass"]
LOGITS = np.array([2.8, 1.6, 0.4, 1.1, -1.5, 0.9, 1.3, 0.2])


def softmax(logits):
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


def temperature_scale(logits, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return softmax(logits / temperature)


def top_k_filter(probs, k):
    k = min(k, len(probs))
    top_k_idx = np.argsort(probs)[-k:]
    filtered = np.zeros_like(probs)
    filtered[top_k_idx] = probs[top_k_idx]
    return filtered / filtered.sum()


def top_p_filter(probs, p):
    order = np.argsort(probs)[::-1]
    sorted_probs = probs[order]
    cumulative = np.cumsum(sorted_probs)
    cutoff = np.searchsorted(cumulative, p) + 1
    keep_idx = order[:cutoff]
    filtered = np.zeros_like(probs)
    filtered[keep_idx] = probs[keep_idx]
    return filtered / filtered.sum()


def sample(probs, seed):
    rng = np.random.default_rng(seed)
    return int(rng.choice(len(probs), p=probs))


def show_distribution(label, probs, seed=0):
    print(f"\n--- {label} ---")
    for tok, pr in sorted(zip(VOCAB, probs), key=lambda x: -x[1]):
        if pr > 0:
            bar = "#" * int(pr * 40)
            print(f"  {tok:<8} {pr:.4f}  {bar}")
    chosen = VOCAB[sample(probs, seed)]
    print(f"  => sampled token: '{chosen}'")


def part_a_demo():
    print("=" * 72)
    print("PART A: Temperature / Top-k / Top-p over a toy next-token distribution")
    print("=" * 72)
    print(f"\nSentence so far: \"The cat sat on the ___\"")
    print(f"Vocabulary: {VOCAB}")
    print(f"Raw logits: {LOGITS}")

    base_probs = softmax(LOGITS)
    show_distribution("Baseline softmax (temperature = 1.0, no filtering)", base_probs)

    for t in [0.3, 1.0, 1.8]:
        probs_t = temperature_scale(LOGITS, temperature=t)
        show_distribution(f"Temperature = {t}", probs_t, seed=1)

    for k in [1, 3, 8]:
        probs_k = top_k_filter(base_probs, k=k)
        show_distribution(f"Top-k, k = {k}", probs_k, seed=2)

    for p in [0.5, 0.9, 1.0]:
        probs_p = top_p_filter(base_probs, p=p)
        show_distribution(f"Top-p (nucleus), p = {p}", probs_p, seed=3)

    print(
        "\nObservations:\n"
        "  - Low temperature (0.3) concentrates almost all probability on the\n"
        "    single best token ('mat'), making output nearly deterministic.\n"
        "  - High temperature (1.8) flattens the distribution, giving unlikely\n"
        "    tokens like 'moon' a real chance of being sampled -- more diverse\n"
        "    but less reliable output.\n"
        "  - Top-k=1 is equivalent to greedy decoding (always picks 'mat').\n"
        "    Top-k=8 keeps the whole vocabulary (no filtering, since len=8).\n"
        "  - Top-p=0.5 keeps only the smallest set of tokens whose cumulative\n"
        "    probability reaches 50% (usually just 'mat' and 'floor'), while\n"
        "    top-p=1.0 keeps everything -- top-p adapts how many tokens are\n"
        "    kept based on how confident the model is, unlike top-k's fixed count."
    )


def part_b_openai_demo():
    print("\n" + "=" * 72)
    print("PART B: Same strategies applied through the real OpenAI API")
    print("=" * 72)

    try:
        from openai import OpenAI
    except ImportError:
        print("\n[skipped] The 'openai' package is not installed.")
        print("Install it with:  pip install openai")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        print("\n[skipped] OPENAI_API_KEY environment variable is not set.")
        print("Set it with:  export OPENAI_API_KEY=\"sk-...\"")
        return

    client = OpenAI()
    prompt = "The cat sat on the"
    model = "gpt-4o-mini"

    configs = [
        {"label": "Low temperature (0.2) -> more deterministic",
         "params": {"temperature": 0.2}},
        {"label": "High temperature (1.4) -> more diverse/random",
         "params": {"temperature": 1.4}},
        {"label": "Top-p = 0.5 (nucleus) -> restrict to a tight probability mass",
         "params": {"top_p": 0.5}},
        {"label": "Top-p = 1.0 -> no nucleus restriction",
         "params": {"top_p": 1.0}},
    ]

    for cfg in configs:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": f"Continue this sentence naturally: '{prompt}'"}],
                max_tokens=20,
                **cfg["params"],
            )
            text = resp.choices[0].message.content.strip()
            print(f"\n--- {cfg['label']} ---")
            print(f"  params: {cfg['params']}")
            print(f"  output: {text}")
        except Exception as e:
            print(f"\n--- {cfg['label']} ---")
            print(f"  [error calling OpenAI API: {e}]")

    print("\n--- Manual top-k (k=5) via logprobs ---")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": f"Continue this sentence naturally: '{prompt}'"}],
            max_tokens=1,
            logprobs=True,
            top_logprobs=5,
        )
        top_candidates = resp.choices[0].logprobs.content[0].top_logprobs
        print("  Top-5 next-token candidates (token, logprob):")
        for cand in top_candidates:
            print(f"    {cand.token!r:>12}  logprob={cand.logprob:.4f}")
        print("  -> pick one of these 5 yourself (e.g. weighted by their")
        print("     probabilities) to implement top-k=5 sampling manually.")
    except Exception as e:
        print(f"  [error calling OpenAI API: {e}]")


if __name__ == "__main__":
    part_a_demo()
    part_b_openai_demo()
    print("\nDone.")
