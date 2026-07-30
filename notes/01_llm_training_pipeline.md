# The Full LLM Training Pipeline

Raw Data -> Tokenization -> Pre-training -> SFT -> RLHF -> Production Model

Each stage transforms the model's capabilities in a distinct way. Skipping any
stage produces a model that is missing a specific, recognizable ability (a
model with only pre-training can't follow instructions; a model with only SFT
but no RLHF tends to be less aligned with nuanced human preferences).

## 1. Raw Data Collection

Massive corpora are gathered from the public web (Common Crawl and similar),
books, code repositories, scientific papers, and licensed/curated datasets.
At this stage the data is raw, noisy, unstructured text - duplicates, spam,
boilerplate, and low-quality pages are common.

Cleaning steps typically applied: deduplication, language filtering,
quality filtering (heuristics or classifiers), toxic/harmful content filtering,
and personally-identifiable-information scrubbing.

## 2. Tokenization

The cleaned text corpus is converted into a fixed vocabulary of tokens using a
subword tokenizer (commonly Byte-Pair Encoding or a variant), trained on a
representative sample of the corpus. The output of this stage is: every
document in the training set represented as a sequence of integer token IDs,
plus the tokenizer itself (needed later at inference time to convert user text
into tokens and generated tokens back into text).

## 3. Pre-training

The bulk of learning happens here. A large decoder-only Transformer is trained
on a next-token-prediction objective across the entire tokenized corpus:
given all previous tokens, predict the next one, and adjust weights to reduce
the prediction error (cross-entropy loss) via backpropagation.

- Scale: hundreds of billions to trillions of tokens, weeks to months on
  thousands of GPUs/TPUs.
- What it produces: a "base model" - extremely good at continuing text in
  a statistically plausible way, but not naturally good at following
  instructions or having a back-and-forth conversation.

## 4. Supervised Fine-Tuning (SFT)

The base model is fine-tuned on a much smaller, curated dataset of
(instruction, ideal response) pairs, often written or reviewed by humans. This
teaches the model the format and behavior expected of an assistant.

- Scale: typically tens of thousands to low millions of examples.
- What it produces: an "instruction-tuned" model that behaves like an
  assistant rather than a raw text-completion engine.

## 5. RLHF (Reinforcement Learning from Human Feedback)

The SFT model's outputs are further refined using human preference data:
humans (or a trained reward model standing in for them) rank multiple model
responses to the same prompt from best to worst. This preference signal is
used to train a reward model, which then guides further training of the
language model (commonly via PPO, or more recent simpler alternatives like
DPO) to produce responses humans prefer.

- What it produces: a model aligned with subtler human preferences -
  helpfulness, honesty, and harmlessness trade-offs.

## 6. Production Model

The RLHF-tuned model is optimized for deployment: quantization or distillation
for efficiency, safety classifiers and guardrails layered around it, systems
for retrieval/tool-use if applicable, and continuous evaluation against
benchmarks and real usage.

## Summary Table

| Stage | Input | Objective | Output |
|---|---|---|---|
| Raw Data | Web, books, code, papers | Collect & clean | Cleaned text corpus |
| Tokenization | Cleaned corpus | Learn subword vocabulary | Token ID sequences + tokenizer |
| Pre-training | Token ID sequences | Next-token prediction | Base model |
| SFT | (instruction, response) pairs | Supervised imitation | Instruction-following model |
| RLHF | Human preference rankings | Preference optimization | Aligned assistant model |
| Production | Aligned model | Efficiency + safety + serving | Deployed model end users talk to |
