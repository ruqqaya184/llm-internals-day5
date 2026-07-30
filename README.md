# Day 5 - How LLMs Work Internally

## Project Overview

This project is Day 5 of an AI/LLM learning plan, focused on understanding how
Large Language Models generate coherent text through next-token prediction,
and why this simple training objective produces powerful emergent
capabilities. It covers the full training pipeline from raw data to a
production model, a step-by-step walkthrough of next-token prediction, a
comparison of the three major Transformer architecture families, a
from-scratch and OpenAI-API-integrated implementation of decoding/sampling
strategies, and a study of emergent capabilities in large models.

## Objectives

- Study the full LLM training pipeline: raw data to tokenization to
  pre-training to SFT to RLHF to production model, and document each stage.
- Demonstrate next-token prediction step by step: tokenize a sentence and
  explain how the model predicts each successive token.
- Compare GPT-style (decoder-only), BERT-style (encoder-only), and T5-style
  (encoder-decoder) architectures, and identify when to choose each.
- Implement temperature, top-p, and top-k sampling strategies in Python,
  integrated with the OpenAI API, and show how each changes the generated
  output.
- Explain why LLMs are autoregressive, generating one token at a time, and
  how a full sentence emerges from repeated predictions.
- Research emergent capabilities: document five behaviors that appear in
  large models without being explicitly trained for them.

## Project Structure
```
llm-internals-day5/
├── README.md                                    <- you are here
├── requirements.txt                              <- Python deps (numpy, openai)
├── notes/
│   ├── 01_llm_training_pipeline.md               <- raw data to production model, stage by stage
│   ├── 02_next_token_prediction_walkthrough.md    <- tokenize -> predict -> sample -> repeat
│   ├── 03_architecture_comparison.md              <- GPT vs BERT vs T5, when to use each
│   └── 04_emergent_capabilities.md                <- 5 documented emergent behaviors
├── src/
│   └── sampling_strategies.py                     <- temperature/top-k/top-p, from scratch + OpenAI API
└── outputs/
    └── run_output.txt                              <- captured console output from running the script
```
## Tasks Completed

1. Training pipeline study - documented all six stages (raw data,
   tokenization, pre-training, SFT, RLHF, production model) in
   notes/01_llm_training_pipeline.md, including what each stage's objective
   is and what capability it adds that the model would otherwise be missing.
2. Next-token prediction walkthrough - notes/02_next_token_prediction_walkthrough.md
   traces a real example ("The cat sat on the") through tokenization,
   embedding, positional encoding, the causal Transformer forward pass,
   softmax, sampling, and the autoregressive append-and-repeat loop.
3. Architecture comparison - notes/03_architecture_comparison.md compares
   GPT-style (decoder-only, causal attention, next-token prediction),
   BERT-style (encoder-only, bidirectional attention, masked language
   modeling), and T5-style (encoder-decoder, span corruption) architectures,
   with a side-by-side table and a practical rule of thumb for choosing each.
4. Sampling strategies implementation - src/sampling_strategies.py
   implements, from scratch in NumPy: temperature_scale(), top_k_filter(),
   top_p_filter(), and a visual, verified demo over a toy next-token
   distribution showing how each strategy reshapes the probability
   distribution and changes which token gets sampled. The script also
   integrates the real OpenAI API (Chat Completions), showing how
   temperature and top_p map directly onto OpenAI's API parameters, and how
   top-k (not natively exposed by the API) can be applied manually by
   requesting per-token logprobs and filtering to the top-k candidates
   yourself before sampling.
5. Autoregression explanation - covered in
   notes/02_next_token_prediction_walkthrough.md: because each step
   conditions on the entire preceding context (including everything the model
   just generated), grammatical structure and topical coherence emerge from
   repeatedly solving the same narrow local prediction problem, without any
   explicit sentence-level plan.
6. Emergent capabilities research - notes/04_emergent_capabilities.md
   documents five behaviors not explicitly trained for: few-shot / in-context
   learning, arithmetic and symbolic manipulation, chain-of-thought reasoning,
   instruction following on novel unseen instructions, and cross-lingual
   transfer, along with a brief note on current explanations for why
   capabilities emerge at particular scale thresholds.

## How to Run

Requirements: Python 3.8+, NumPy, and the openai package.

```bash
cd llm-internals-day5
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Part A (from-scratch sampling demo) runs with no setup required:
python3 src/sampling_strategies.py
```

Part A (from-scratch temperature/top-k/top-p over a toy distribution) runs
immediately with no API key, and is what produced outputs/run_output.txt.

Part B (real OpenAI API calls) additionally requires an API key:
```bash
export OPENAI_API_KEY="sk-..."
python3 src/sampling_strategies.py
```
Without a key set, Part B is skipped gracefully with a clear message; it does
not stop Part A from running and does not error out.

Expected behavior: the script prints the baseline softmax distribution over a
toy 8-word vocabulary, then re-computes and displays that distribution under
three temperature values, three top-k values, and three top-p values, sampling
one token from each and printing a bar-chart-style visualization, followed by
a written summary of the observed effects. A captured run is saved in
outputs/run_output.txt.

## Learning Outcomes

- Can describe every stage of the LLM training pipeline and what unique
  capability each stage contributes, from raw data cleaning through RLHF to a
  deployed production model.
- Can trace a concrete sentence through tokenization, embedding, the causal
  Transformer forward pass, softmax, and sampling, and explain why
  autoregressive generation (one token at a time, conditioned on everything
  generated so far) is what allows coherent full sentences to emerge from a
  purely local, per-token prediction objective.
- Can compare GPT-style, BERT-style, and T5-style architectures and choose the
  right one for a given task based on whether it requires open-ended
  generation, classification/understanding of fixed input, or genuine
  sequence-to-sequence transformation.
- Implemented and verified temperature, top-k, and top-p sampling from
  scratch, and connected that understanding to the real OpenAI API's
  temperature and top_p parameters, including how to manually implement
  top-k filtering using the API's logprobs output.
- Can name and explain five emergent capabilities of large language models
  and why they are notable - they were not explicit training objectives.

## Push This Project to GitHub (Linux steps)

Run these from the project's root folder (llm-internals-day5/):

```bash
cat > .gitignore << 'GITIGNORE'
venv/
__pycache__/
*.pyc
.env
GITIGNORE

git init
git config user.name "Ruqqaya Bibi"
git config user.email "you@example.com"
git add .
git commit -m "Day 5: How LLMs work internally"
git branch -M main
git remote add origin https://github.com/<your-username>/llm-internals-day5.git
git push -u origin main
```

Or with the GitHub CLI installed, the last four lines collapse to:
```bash
gh auth login
gh repo create llm-internals-day5 --public --source=. --remote=origin --push
```

Important: never commit your OPENAI_API_KEY or any real API key to
GitHub. Keep it in an environment variable or an untracked .env file (the
.gitignore above already excludes .env).

## Author

Ruqqaya Bibi
