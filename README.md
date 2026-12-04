<p align="center">
  <img src="assets/saturn-banner.jpg" alt="Saturn, a family of time-series foundation models for physical systems, by Forgis" width="100%">
</p>

<p>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json&style=flat-square" alt="uv"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.9%2B-FF5A00?style=flat-square&labelColor=13212A" alt="Python 3.9+"></a>
  <a href="https://huggingface.co/spaces/Forgis/Saturn"><img src="https://img.shields.io/badge/weights-Hugging_Face-FFD21E?style=flat-square&labelColor=13212A" alt="Weights on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC_BY--NC--SA_4.0-56626A?style=flat-square&labelColor=13212A" alt="License: CC BY-NC-SA 4.0"></a>
</p>

Saturn is a family of time-series foundation models for physical systems. Each model encodes a
recording of a physical system into one frozen representation of its state, from which a light head
answers three questions: classification of state (C), anomaly identification (A) and forecasting
events (FE). This repository contains the encoder and the code to load the released weights and
compute representations.

Saturn comes in three sizes that share one architecture and differ only in width. 

The three model cards are collected on the [Saturn page](https://huggingface.co/spaces/Forgis/Saturn) on Hugging Face.

Each model is selected in the code by its keyword shown below.

| Model      | Checkpoint                                                     | Keyword      |   `d` | Heads | `d_ff` | Parameters |
|------------|----------------------------------------------------------------|--------------|------:|------:|-------:|-----------:|
| Saturn-1M  | [Forgis/saturn-1m](https://huggingface.co/Forgis/saturn-1m)    | `saturn-1m`  |    96 |     2 |    384 |    972,768 |
| Saturn-10M | [Forgis/saturn-10m](https://huggingface.co/Forgis/saturn-10m)  | `saturn-10m` |   320 |     5 |  1,280 | 10,625,600 |
| Saturn-20M | [Forgis/saturn-20m](https://huggingface.co/Forgis/saturn-20m)  | `saturn-20m` |   448 |     7 |  1,792 | 20,782,272 |

* **Keyword:** the name passed to `load_pretrained` or `--model`.
* **`d`:** model width, the size of each token and of the output embedding.
* **Heads:** attention heads per block.
* **`d_ff`:** hidden width of the feed-forward layer in each block, 4 × `d`.
* **Parameters:** total number of weights.

All sizes have L = 8 blocks, patch P = 16 (time steps per token) and context T = 512 (time steps per
window).

## Installation

The repository is managed with [uv](https://docs.astral.sh/uv/). `uv sync` creates a virtual
environment with the exact versions pinned in `uv.lock`:

```bash
git clone https://github.com/Forgis-Labs/Saturn
cd Saturn
uv sync
```

Run code inside that environment with `uv run`, for example `uv run python my_script.py`. Without
uv, `pip install -e .` in the clone, or `pip install git+https://github.com/Forgis-Labs/Saturn`
without one, installs the same package and the `saturn-embed` command.

The package depends on `torch`, `numpy`, `safetensors` and `huggingface_hub`. It runs on CPU and
GPU.

## Quick start

```python
import torch
from saturn import load_pretrained, embed

model = load_pretrained("saturn-10m", device="cuda" if torch.cuda.is_available() else "cpu")

x = torch.randn(8, 512, 3)      # (batch, time steps, channels), raw values
z = embed(model, x)             # (8, 320): one embedding per window
```

Replace `"saturn-10m"` with `"saturn-1m"` or `"saturn-20m"` for the other sizes. The first call
downloads the checkpoint from Hugging Face into the local cache; later calls read the cache. The
Hugging Face repository id also works, for example `load_pretrained("Forgis/saturn-10m")`.

`embed` accepts a NumPy array or a tensor, runs in batches without gradients and returns a float32
CPU tensor. With `pool="attn"` (default) the embedding is the attention-pooled summary, and with
`pool="mean"` it is the mean of the window's tokens, leaving out padded channels; both have shape
`(n_windows, d_model)`. With `pool="middle"` it is the middle-block readout described below, of
shape `(n_windows, n_channels, d_model)`.

The attention-pooled summary is one example of a readout. The [CAFE benchmark](https://huggingface.co/datasets/Forgis/CAFE)
offers each model up to four readouts and picks one per model on validation data. Saturn-1M,
Saturn-10M and Saturn-20M pick the middle block: the hidden state after block 4 of 8, before the
final normalisation, averaged over the time patches of each channel:

```python
middle = embed(model, x, pool="middle")       # (8, 3, 320): one vector per channel
```

Padded channels get zero vectors.

## Weights

Each keyword maps to a Hugging Face checkpoint holding two files, `model.safetensors` and
`config.json`:

| Keyword      | Checkpoint                                                    |
|--------------|---------------------------------------------------------------|
| `saturn-1m`  | [Forgis/saturn-1m](https://huggingface.co/Forgis/saturn-1m)   |
| `saturn-10m` | [Forgis/saturn-10m](https://huggingface.co/Forgis/saturn-10m) |
| `saturn-20m` | [Forgis/saturn-20m](https://huggingface.co/Forgis/saturn-20m) |

The mapping is in [`saturn/models.env`](saturn/models.env):

```
SATURN_1M=Forgis/saturn-1m
SATURN_10M=Forgis/saturn-10m
SATURN_20M=Forgis/saturn-20m
```

An environment variable of the same name overrides an entry, for example
`export SATURN_10M=<namespace>/<repository>`. To work offline, download a checkpoint once and pass
its directory instead of a keyword:

```bash
hf download Forgis/saturn-10m --local-dir weights/saturn-10m
```

```python
model = load_pretrained("weights/saturn-10m")
```

## Inputs

* **Shape:** `(batch, time steps, channels)`, float.
* **Values:** raw. The encoder standardises each channel of each window itself and keeps the
  channel's level and scale as an extra input, so no scaling is needed beforehand.
* **Length:** the models were trained on windows of 512 steps, and 512 is the recommended length.
  Other lengths are accepted; they are right-padded to a multiple of 16 steps.
* **Channels:** any number, in any order. Every channel is tokenized with the same weights, and
  attention runs across all channels and time steps of a window.
* **Different channel counts in one batch:** zero-pad the missing channels and pass
  `channel_mask`, a boolean `(batch, channels)` array with `True` for a padded channel. Padded
  channels do not change the outputs of the real channels, up to floating-point rounding.
* **Missing values:** not handled. A `NaN` or `inf` anywhere in a window turns the embeddings of
  the whole window into `NaN`, because attention mixes all channels. Fill or drop missing values
  before encoding.
* **Precision:** the model runs in float32, bfloat16 or float16, for example
  `model.to(torch.bfloat16)`. Pass inputs as float32; the window statistics are computed in float32
  so that raw values do not overflow.

```python
import numpy as np

a = np.random.randn(512, 2)                         # a window with 2 channels
b = np.random.randn(512, 5)                         # a window with 5 channels
x = np.zeros((2, 512, 5), dtype=np.float32)
x[0, :, :2], x[1] = a, b
mask = np.array([[False, False, True, True, True],
                 [False, False, False, False, False]])
z = embed(model, x, channel_mask=mask)              # (2, 320)
```

## Token-level outputs

Calling the model directly returns every token and, optionally, every block's output:

```python
with torch.no_grad():
    out = model(x, return_hidden_states=True)

out.tokens          # (8, 32, 3, 320): one token per (16-step patch, channel), after the final norm
out.summary         # (8, 320): attention-pooled summary, the same as embed(model, x)
out.mean_pool()     # (8, 320): mean of the valid tokens, the same as embed(model, x, pool="mean")
out.token_pad       # (8, 32, 3): True for tokens of padded channels
out.hidden_states   # list of 8 tensors of shape (8, 32, 3, 320), one per block
```

## Command line

The package installs the command `saturn-embed`. It embeds windows stored in a `.npy` file of shape
`(n_windows, n_steps, n_channels)` and writes the embeddings to a `.npy` file:

```bash
uv run saturn-embed --model saturn-10m --input windows.npy --output embeddings.npy
```

`--model` takes a keyword, a Hugging Face repository id or a local weights directory. Options:
`--channel-mask mask.npy` (boolean `(n_windows, n_channels)`, `True` for a padded channel),
`--pool attn|mean|middle`, `--batch-size`, `--device`.

## Architecture

1. **Input layer.** Each channel is standardised over the window, so that its shape is encoded
   independently of its scale. The level is re-injected: the window mean `mu` and standard
   deviation `sigma` of each channel give a level embedding
   `0.5 * LayerNorm(Linear([sign(mu) * log1p(|mu|), log1p(sigma)]))`, added to every token of that
   channel.
2. **Tokenizer.** Each patch of 16 steps becomes one token per channel through the three branches of
   the token generator of [Mantis](https://arxiv.org/abs/2502.15637): two non-causal convolutions with a kernel of 41 steps, wider than
   the patch, over the standardised signal and its first difference, and an embedding of the mean
   and standard deviation of the patch. All weights are shared across channels.
3. **Blocks.** L = 8 pre-norm Transformer blocks with bidirectional attention over all tokens of the
   window, across time and across channels. Rotary position embeddings encode the time-patch index.
   Long skip connections feed the outputs of blocks 1, 2 and 3 into the inputs of blocks 8, 7 and 6.
4. **Pooling.** After a final LayerNorm, attention pooling reduces the token grid to a single vector.

## Running the benchmark

To score Saturn on classification, anomaly identification and forecasting events, see the
[CAFE benchmark](https://huggingface.co/datasets/Forgis/CAFE). Scores of Saturn and other models are on the
[CAFE leaderboard](https://huggingface.co/spaces/Forgis/CAFE-leaderboard).

## Tests

```bash
uv run ruff check .
uv run pytest
```

GitHub Actions runs both on every push to `main` and on every pull request.

<!-- Citation: replace with the arXiv BibTeX once the report is on arXiv.
## Citation

```bibtex
@techreport{saturn2026,
  title       = {Saturn: the frontier time-series foundation model for physical systems},
  author      = {Maggioni, Riccardo and Petersen, Jonas and Jawahar, Pratik and Rupf, Nicola and Mazzoleni, Camilla and Martelli, Federico},
  institution = {Forgis},
  type        = {Technical report},
  year        = {2026}
}
```
-->

## License

Released under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license.
See `LICENSE`.
