import json

import numpy as np
import torch
from safetensors.torch import save_file

from saturn import PRESETS, SaturnConfig, SaturnEncoder, embed, get_config, load_pretrained
from saturn.io import read_env_file, repo_id, resolve

TINY = SaturnConfig(d_model=32, n_heads=2, d_ff=64)


def test_preset_parameter_counts():
    counts = {name: sum(p.numel() for p in SaturnEncoder(cfg).parameters())
              for name, cfg in PRESETS.items()}
    assert counts == {"saturn-1m": 972_768, "saturn-10m": 10_625_600, "saturn-20m": 20_782_272}


def test_output_shapes():
    torch.manual_seed(0)
    model = SaturnEncoder(TINY).eval()
    x = torch.randn(2, 100, 3)
    out = model(x, return_hidden_states=True)
    assert out.tokens.shape == (2, 7, 3, 32)
    assert out.summary.shape == (2, 32)
    assert out.mean_pool().shape == (2, 32)
    assert out.token_pad.shape == (2, 7, 3) and not out.token_pad.any()
    assert len(out.hidden_states) == 8 and out.hidden_states[0].shape == (2, 7, 3, 32)


def test_padded_channels_do_not_change_valid_outputs():
    torch.manual_seed(0)
    model = SaturnEncoder(TINY).eval()
    x = torch.randn(2, 64, 2) * 3 + 1
    padded = torch.cat([x, torch.zeros(2, 64, 3)], dim=2)
    mask = torch.tensor([[False, False, True, True, True]] * 2)
    with torch.no_grad():
        a = model(x)
        b = model(padded, channel_mask=mask)
    torch.testing.assert_close(a.summary, b.summary, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a.mean_pool(), b.mean_pool(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a.tokens, b.tokens[:, :, :2], atol=1e-5, rtol=1e-5)


def test_load_pretrained(tmp_path):
    torch.manual_seed(0)
    model = SaturnEncoder(TINY).eval()
    (tmp_path / "m").mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()},
              str(tmp_path / "m" / "model.safetensors"))
    (tmp_path / "m" / "config.json").write_text(json.dumps(TINY.to_dict()))
    loaded = load_pretrained(tmp_path / "m")
    x = torch.randn(3, 48, 4)
    with torch.no_grad():
        assert torch.equal(model(x).summary, loaded(x).summary)


def test_embed():
    torch.manual_seed(0)
    model = SaturnEncoder(TINY)
    x = np.random.default_rng(0).normal(size=(5, 32, 2)).astype(np.float32)
    z_attn = embed(model, x, batch_size=2)
    z_mean = embed(model, x, pool="mean")
    assert z_attn.shape == z_mean.shape == (5, 32)
    with torch.no_grad():
        assert torch.allclose(z_attn, model(torch.from_numpy(x)).summary, atol=1e-6)


def test_get_config():
    assert get_config("saturn-20m") == SaturnConfig(d_model=448, n_heads=7, d_ff=1792)


def test_model_keywords(tmp_path, monkeypatch):
    env = read_env_file()
    assert sorted(env) == ["SATURN_10M", "SATURN_1M", "SATURN_20M"]
    for name in PRESETS:
        monkeypatch.delenv(name.upper().replace("-", "_"), raising=False)
        assert repo_id(name) == env[name.upper().replace("-", "_")]
    monkeypatch.setenv("SATURN_10M", "someone/other-repo")
    assert repo_id("saturn-10m") == "someone/other-repo"
    assert resolve(tmp_path) == tmp_path


def test_embed_middle_block():
    torch.manual_seed(0)
    model = SaturnEncoder(TINY)
    x = torch.randn(3, 64, 4)
    mask = torch.tensor([[False, False, True, True]] * 3)
    z = embed(model, x, channel_mask=mask, pool="middle")
    assert z.shape == (3, 4, 32)
    with torch.no_grad():
        ref = model(x, channel_mask=mask, return_hidden_states=True).hidden_states[3].mean(dim=1)
    torch.testing.assert_close(z[:, :2], ref[:, :2])
    assert not z[:, 2:].any()


def test_low_precision_large_values():
    x = torch.randn(2, 64, 3, generator=torch.Generator().manual_seed(1)) * 1e4 + 5e4
    torch.manual_seed(0)
    ref = embed(SaturnEncoder(TINY), x)
    for dtype in (torch.bfloat16, torch.float16):
        torch.manual_seed(0)
        model = SaturnEncoder(TINY).to(dtype)
        for pool in ("attn", "mean", "middle"):
            z = embed(model, x, pool=pool)
            assert z.dtype == torch.float32 and torch.isfinite(z).all()
        torch.testing.assert_close(embed(model, x), ref, atol=0.05, rtol=0.05)


def test_resolve(tmp_path, monkeypatch):
    import saturn.io as sio

    calls = []
    monkeypatch.setattr(sio, "_download", lambda repo: calls.append(repo) or tmp_path)
    assert resolve(tmp_path) == tmp_path
    assert resolve("Forgis/saturn-10m") == tmp_path and calls == ["Forgis/saturn-10m"]
    monkeypatch.delenv("SATURN_1M", raising=False)
    resolve("saturn-1m")
    assert calls[-1] == read_env_file()["SATURN_1M"]
    import pytest

    with pytest.raises(FileNotFoundError):
        resolve(tmp_path / "missing")
