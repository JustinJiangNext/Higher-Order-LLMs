# Higher-Order-LLMs: a tiny Transformer from scratch

This project trains a complete causal language model on a Mac-sized compute
budget. The notebook is the guided experiment; the Python files keep data,
model, and training details modular and reusable.

## Design decisions

### 1. Decoder-only, not encoder-decoder

"Encoder/decoder" can mean either tokenization or Transformer architecture.
Here, UTF-8 supplies the out-of-the-box **text encoder and decoder**, while the
neural model is a custom **decoder-only causal Transformer**. A separate
Transformer encoder is useful for translation and other sequence-to-sequence
tasks, but it adds parameters and is unnecessary for next-token text
generation.

### 2. Byte tokens

Python's built-in UTF-8 codec maps text reversibly to 256 byte values. This
has no vocabulary file, training phase, unknown token, or tokenizer dependency.
Its tradeoff is longer sequences than BPE/SentencePiece, so a learned subword
tokenizer would be a sensible later optimization.

### 3. Our Transformer blocks

`model.py` implements the model's learning architecture. In particular,
`CausalSelfAttention` explicitly implements:

1. learned Q/K/V projections;
2. splitting and merging multiple attention heads;
3. scaled query-key dot products;
4. a causal lower-triangular mask;
5. softmax attention weights and value aggregation.

The residual block, feed-forward network, learned positional embeddings, loss,
and autoregressive generation are also assembled locally. PyTorch supplies only
low-level tensor operations and ordinary layers such as `Linear`, `Embedding`,
and `LayerNorm`; neither `nn.MultiheadAttention` nor `nn.Transformer` is used.

### 4. Mac-friendly defaults

The default model has four layers, four heads, width 128, context length 128,
and roughly 0.85 million trainable parameters. Embedding/output weights are tied
to reduce size. Training uses float32 for simple, predictable MPS behavior and
automatically falls back to CPU. The code avoids compilation, distributed
training, mixed precision, and large dataloaders.

If memory is tight, lower `batch_size` first. If training is too slow, lower
`block_size` or `max_steps`. If the model underfits and the loss is still
falling, increase `max_steps` before increasing the architecture.

### 5. Training text

The default is [Tiny Shakespeare][tiny-shakespeare]. It is small, downloads
quickly, and makes the entire pipeline easy to inspect. It is appropriate for
learning whether the model can reproduce local spelling, punctuation, names,
and dramatic structure—not for building a general assistant. Its generated
text will inherit a narrow Shakespearean distribution.

For a stronger small-language-model experiment, [TinyStories][tinystories]
was specifically created to study whether very small models can learn coherent
English stories. It is a better semantic target but is much larger and requires
a more involved streaming/subsampling pipeline. A practical progression is:

- prove the implementation on Tiny Shakespeare;
- replace the corpus with a curated 10–100 MB plain-text TinyStories subset;
- use a learned subword tokenizer and a longer context only after profiling.

Any UTF-8 text can be used by passing its path to `load_tokens`. Only use text
you have permission to train on, and remember that dataset quality, duplication,
privacy, and representational bias matter even for small experiments.

## Project layout

```text
Higher-Order-LLMs/
├── higher_order_llm.ipynb  # guided download → train → generate workflow
├── config.py               # model and training settings
├── tokenizer.py            # reversible byte encoder/decoder
├── data.py                 # corpus download, loading, splitting, batching
├── model.py                # custom attention and Transformer implementation
├── training.py             # device, evaluation, optimization, checkpoints
├── tests/test_smoke.py     # fast correctness/smoke tests
└── requirements.txt
```

## Run

From this directory, using the environment in the parent workspace:

```bash
../.venv/bin/python -m pip install -r requirements.txt
../.venv/bin/python -m unittest discover -s tests -v
../.venv/bin/jupyter notebook higher_order_llm.ipynb
```

Or create a clean environment with Python 3.9+ and install
`requirements.txt`. Run the notebook top to bottom. The first data cell downloads
the corpus into `data/`; training writes a restorable checkpoint under
`checkpoints/`.

The default 1,000 steps are an educational run, not full pretraining. Expect
loss to improve and local style to emerge, but not broad knowledge or robust
reasoning.

[tiny-shakespeare]: https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare
[tinystories]: https://arxiv.org/abs/2305.07759
