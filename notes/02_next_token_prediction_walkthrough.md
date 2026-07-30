# Next-Token Prediction, Step by Step

## Example sentence

We'll walk through how a decoder-only model would generate the continuation of:
## Step 1: Tokenization

The input string is split into subword tokens by the model's tokenizer (e.g.
GPT-2's byte-pair encoding). A plausible tokenization:
(Note the leading spaces are typically part of the token itself in
GPT-2-style BPE - " cat" is a different token than "cat".) Each token string
maps to an integer ID via the tokenizer's vocabulary, e.g.:
(illustrative IDs)

## Step 2: Embedding + Positional Encoding

Each token ID is looked up in the model's embedding table to get a dense
vector, and a positional encoding/embedding is added so the model knows token
0 comes before token 1, and so on:
This gives a matrix of shape (5, d_model) - one row per token.

## Step 3: Forward Pass Through N Transformer Layers

This matrix passes through the stack of Transformer decoder blocks (causal
self-attention + FFN, repeated N times). Because the attention is causal,
when computing the representation at position 4 (" the"), the model can look
at positions 0 to 4 but not any future position (there isn't one yet - we're
still generating).

## Step 4: Output Projection

The final hidden state at the last position (position 4, corresponding to
" the") is projected through a linear layer into a vector of size
vocab_size (e.g. 50,257 for GPT-2), producing a raw score ("logit") for
every possible next token.

## Step 5: Softmax -> Probability Distribution

Softmax converts those logits into a probability distribution over the
entire vocabulary:
## Step 6: Sampling

A token is chosen from this distribution using a decoding strategy (greedy,
temperature sampling, top-k, top-p - see src/sampling_strategies.py for the
actual implementation). Suppose " mat" is selected.

## Step 7: Append and Repeat (Autoregression)

The chosen token is appended to the sequence:
The entire updated sequence (now 6 tokens) is fed back through the model
from scratch (in practice, key/value caching avoids recomputing the earlier
positions - but conceptually, the model again looks at everything so far) to
predict the 7th token, e.g. ".", then that gets appended, and the process
repeats until an end-of-sequence token is generated or a length limit is hit.

## Why This Simple Loop Produces Coherent Sentences

Each individual step is "just" predicting one token from a probability
distribution learned over enormous amounts of text. But because:

1. The model conditions on the entire preceding context at every step
   (via causal self-attention), and
2. That context includes everything it just generated,

the process is self-consistent: each new token is chosen to be plausible
given everything said so far, so grammatical structure, topic coherence,
and even long-range logical consistency emerge from repeatedly solving the
same narrow local prediction problem - not from any explicit sentence-level
plan the model computes in advance.
