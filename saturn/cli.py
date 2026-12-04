"""Embed windows stored in a .npy file with a pretrained Saturn encoder.

    saturn-embed --model saturn-10m --input windows.npy --output emb.npy

The input array has shape (n_windows, n_steps, n_channels). An optional boolean
(n_windows, n_channels) array marks padded channels with True. The output has shape
(n_windows, d) for --pool attn or mean, and (n_windows, n_channels, d) for --pool middle.
"""

import argparse

import numpy as np
import torch

from .encoder import POOLS, embed
from .io import load_pretrained


def main() -> None:
    ap = argparse.ArgumentParser(prog="saturn-embed", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="saturn-1m, saturn-10m, saturn-20m, a Hugging Face repository id, "
                         "or a local weights directory")
    ap.add_argument("--input", required=True, help=".npy array (n_windows, n_steps, n_channels)")
    ap.add_argument("--output", required=True, help="where to write the embeddings (.npy)")
    ap.add_argument("--channel-mask", help="optional .npy bool array (n_windows, n_channels)")
    ap.add_argument("--pool", choices=POOLS, default="attn")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model = load_pretrained(args.model, device=args.device)
    x = np.load(args.input).astype(np.float32)
    mask = np.load(args.channel_mask).astype(bool) if args.channel_mask else None
    z = embed(model, x, channel_mask=mask, pool=args.pool, batch_size=args.batch_size)
    np.save(args.output, z.numpy())
    print(f"{tuple(x.shape)} -> {tuple(z.shape)} written to {args.output}")


if __name__ == "__main__":
    main()
