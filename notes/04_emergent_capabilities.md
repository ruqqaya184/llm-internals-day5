# Emergent Capabilities in Large Language Models

"Emergent" capabilities are behaviors that appear in sufficiently large models
trained purely on next-token prediction, without any task-specific training
for that behavior - and that are typically absent or much weaker in smaller
models trained the same way. The model was never given labeled examples of
"how to do arithmetic" or "how to follow a new instruction format" as an
explicit objective; the capability shows up as a byproduct of scale plus the
diversity of the pre-training data.

## 1. Few-Shot / In-Context Learning

Given only a handful of examples of a task inside the prompt itself (no
gradient updates, no fine-tuning), sufficiently large models can generalize to
new instances of that task at inference time. For example, showing a model
three examples of translating English phrases to French, then giving it a
new English phrase, often produces a correct French translation - purely from
pattern-matching within the prompt, a capability that scales up sharply with
model size and was not the explicit pre-training objective.

## 2. Arithmetic and Symbolic Manipulation

Multi-digit addition, multiplication, and other symbolic operations were not
directly optimized for during pre-training (the objective is just "predict
the next token"), yet large models can perform them with reasonable accuracy,
especially with techniques like chain-of-thought prompting. Smaller models
trained on the same kind of data largely fail at this, while performance
improves sharply past certain scale thresholds.

## 3. Chain-of-Thought Reasoning

When prompted to "think step by step," large models produce intermediate
reasoning steps that measurably improve their accuracy on multi-step problems
(logic puzzles, word problems, multi-hop question answering). This
step-by-step reasoning behavior barely helps or even hurts smaller models, but
becomes a reliable, large accuracy boost once models cross a certain scale.

## 4. Instruction Following on Novel, Unseen Instructions

Even before instruction-tuning, sufficiently large base models show some
ability to follow instructions phrased in ways not directly present in their
pre-training data, simply because they've absorbed the general concept of
"instruction -> corresponding behavior" from the diversity of web text (forum
posts, Q&A sites, tutorials). This gets much stronger after SFT/RLHF, but a
surprising amount of raw capability is already latent in the base model.

## 5. Cross-Lingual Transfer

A model trained predominantly on one language (or a mix dominated by one
language, e.g. English) can often perform reasonably on tasks in other
languages it saw comparatively little of during training - translating,
answering questions, or continuing text - because large models build shared,
language-agnostic representations of concepts that transfer across languages,
rather than memorizing each language's patterns in isolation.

## Why This Happens (Brief Note)

There isn't full scientific consensus on why capabilities "emerge" at
particular scale thresholds rather than improving smoothly. Leading
explanations include: certain capabilities requiring a minimum amount of
model capacity to represent the necessary circuits at all (below which
performance looks flat/random and above which it jumps), and evaluation
metrics themselves being discontinuous (e.g. exact-match scoring can look like
a sudden jump even if the underlying probability of the correct answer was
improving smoothly). This is an active area of interpretability and scaling
research, not a settled question.
