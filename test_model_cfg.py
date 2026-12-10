"""Equivalence test: model_cfg.py with the default config must be the same model as small_character_model.py.

Same seed -> same weights, same outputs (eval and train mode), same losses over a few AdamW steps.
Also checks that every non-default switch builds and trains one step. Runs on CPU for determinism.

    python test_model_cfg.py
"""
from contextlib import chdir
from pathlib import Path

import torch

import model_cfg as mc


def load_original():
    # the original trains at import time, so exec everything above the training call instead
    source = Path(__file__).with_name('small_character_model.py')
    src = source.read_text(encoding='utf-8')
    cut = src.index('model = BigramLanguageModel()')
    ns = {'__name__': 'small_character_model'}
    with chdir(source.parent):
        exec(compile(src[:cut], str(source), 'exec'), ns)
    ns['device'] = 'cpu'
    return ns


def build_pair(ns, seed=1337):
    torch.manual_seed(seed)
    orig = ns['BigramLanguageModel']()
    torch.manual_seed(seed)
    new = mc.BigramLanguageModel(mc.ModelConfig(vocab_size=ns['vocab_size']))
    return orig, new


def batch(ns, batch_size=4):
    return mc.get_batch(ns['train'], ns['block_size'], batch_size, 'cpu')


def test_same_weights(ns):
    orig, new = build_pair(ns)
    a, b = orig.state_dict(), new.state_dict()
    assert list(a) == list(b), f"parameter names differ:\n{set(a) ^ set(b)}"
    for k in a:
        assert torch.equal(a[k], b[k]), f"weights differ at {k}"


def test_same_outputs(ns):
    orig, new = build_pair(ns)
    x, y = batch(ns)
    orig.eval(); new.eval()
    lo, lso = orig(x, y)
    ln, lsn = new(x, y)
    assert torch.equal(lo, ln) and torch.equal(lso, lsn), "eval-mode outputs differ"
    orig.train(); new.train()
    torch.manual_seed(0); lo, lso = orig(x, y)
    torch.manual_seed(0); ln, lsn = new(x, y)
    assert torch.equal(lo, ln) and torch.equal(lso, lsn), "train-mode outputs differ (dropout order?)"


def test_same_training(ns, steps=5):
    orig, new = build_pair(ns)
    opt_o = torch.optim.AdamW(orig.parameters(), lr=3e-4)
    opt_n = torch.optim.AdamW(new.parameters(), lr=3e-4)
    for step in range(steps):
        x, y = batch(ns)
        torch.manual_seed(step); _, lo = orig(x, y)
        torch.manual_seed(step); _, ln = new(x, y)
        assert torch.equal(lo, ln), f"loss differs at step {step}: {lo.item()} vs {ln.item()}"
        for opt, loss in ((opt_o, lo), (opt_n, ln)):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def test_switches(ns):
    small = dict(vocab_size=ns['vocab_size'], block_size=16, n_embedding=32, num_heads=4, n_layers=2)
    variants = [
        dict(dropout_emb=0.1), dict(dropout_ffn_hidden=0.1), dict(dropout_attn=0.0, dropout_proj=0.0, dropout_ffn=0.0),
        dict(proj="identity"), dict(proj="frozen_orthogonal"), dict(proj="wide_linear"),
        dict(activation="gelu"), dict(activation="silu"), dict(activation="swiglu"), dict(activation="swiglu", dropout_ffn_hidden=0.1),
        dict(ffn_mult=1), dict(norm="rmsnorm"), dict(norm="none"), dict(norm_position="post"), dict(residual=False),
        dict(residual=False, norm_position="post"), dict(attn_scale_dim="head_size"), dict(ln_f_calls=1), dict(ln_f_calls=0),
    ]
    for v in variants:
        torch.manual_seed(0)
        model = mc.BigramLanguageModel(mc.ModelConfig(**small, **v))
        x, y = mc.get_batch(ns['train'], 16, 4, 'cpu')
        _, loss = model(x, y)
        loss.backward()
        assert torch.isfinite(loss), f"non-finite loss for {v}"
    frozen = mc.BigramLanguageModel(mc.ModelConfig(**small, proj="frozen_orthogonal"))
    assert not any(p.requires_grad for n, p in frozen.named_parameters() if '.sa.proj.' in n), "frozen proj is trainable"


if __name__ == '__main__':
    ns = load_original()
    for test in (test_same_weights, test_same_outputs, test_same_training, test_switches):
        test(ns)
        print(f"PASS {test.__name__}")
