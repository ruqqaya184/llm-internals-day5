# GPT-style vs. BERT-style vs. T5-style Architectures

## 1. GPT-style - Decoder-Only

Structure: a stack of Transformer decoder blocks using causal (masked)
self-attention only - every position can attend only to itself and earlier
positions. No encoder, no cross-attention.

Training objective: next-token prediction (autoregressive language
modeling) - predict token t+1 given tokens 1..t.

Strengths: open-ended text generation, conversation, code completion,
few-shot in-context learning, anything where output is generated left-to-right
without a fixed-length "answer slot."

When to choose it: general-purpose text generation, chatbots, creative
writing, code generation, agents that need to produce free-form multi-step
output. This is the dominant architecture for today's general-purpose
assistants (GPT-4-class models, LLaMA, Claude, Mistral, etc.).

## 2. BERT-style - Encoder-Only

Structure: a stack of Transformer encoder blocks using bidirectional
self-attention - every position can attend to every other position,
including ones after it, since the whole input is available at once.

Training objective: Masked Language Modeling (MLM) - randomly mask some
tokens in the input and train the model to predict them using both left and
right context, plus often an auxiliary objective like Next Sentence
Prediction.

Strengths: producing a rich, context-aware representation of a fixed
input, used for classification/understanding tasks rather than generation -
sentiment analysis, named entity recognition, semantic search/embeddings,
sentence-pair classification.

When to choose it: when the task is to understand or classify existing
text rather than generate new text, and the full input is available upfront
with no need for left-to-right generation - e.g. building a search/embedding
system, a document classifier, or an information-extraction pipeline.

## 3. T5-style - Encoder-Decoder

Structure: a full encoder (bidirectional self-attention) processes the
input, and a separate decoder (causal self-attention + cross-attention into
the encoder's output) generates the output - the original 2017 Transformer
design, generalized to treat every NLP task as "text-to-text."

Training objective: span-corruption (mask contiguous spans of the input
and train the decoder to reconstruct them) during pre-training, then
fine-tuned per task, always framed as text-in/text-out.

Strengths: tasks with a clear, distinct input and output that may differ
substantially in length or structure - translation, summarization,
question-answering with a fixed passage, structured data-to-text generation.

When to choose it: when the task is genuinely sequence-to-sequence with a
clearly separate source and target (e.g. machine translation, summarizing a
long document into a short one, or converting structured data into a
sentence), especially when the input needs full bidirectional understanding
before any output token is produced.

## Side-by-Side Comparison

| | GPT-style (decoder-only) | BERT-style (encoder-only) | T5-style (encoder-decoder) |
|---|---|---|---|
| Attention | Causal (masked) | Bidirectional | Encoder: bidirectional, Decoder: causal + cross-attention |
| Pre-training objective | Next-token prediction | Masked language modeling | Span corruption (text-to-text) |
| Natural output | Free-form generated text | A representation/label, not new text | Generated text, often a different length/structure than input |
| Typical use cases | Chat, generation, completion, agents | Classification, embeddings, extraction | Translation, summarization, structured seq2seq |
| Can it generate open-ended text? | Yes, natively | No (not designed for generation) | Yes, but conditioned on a fixed input via the encoder |
| Example models | GPT-2/3/4, LLaMA, Claude, Mistral | BERT, RoBERTa, DistilBERT | T5, BART, the original 2017 Transformer |

## Practical Rule of Thumb

- Need to generate open-ended text or hold a conversation? -> GPT-style.
- Need to classify, extract, or embed existing text (no generation)? ->
  BERT-style.
- Need to transform a specific input into a specific, differently-shaped
  output (translate, summarize, structured-to-text)? -> T5-style - though in
  practice, sufficiently large decoder-only models can also be prompted to do
  these tasks well, which is part of why decoder-only architectures have
  become the default choice for most new general-purpose systems.
