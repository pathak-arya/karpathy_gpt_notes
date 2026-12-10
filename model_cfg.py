from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# config version of small_character_model.py: same model, every architecture choice is a switch.
# defaults reproduce the original exactly (same weights for the same seed), quirks included.


@dataclass
class ModelConfig:
    vocab_size: int = 65            # set from the data
    block_size: int = 256
    n_embedding: int = 384
    num_heads: int = 6
    n_layers: int = 6
    # dropout per site; the first three are the original's sites
    dropout_attn: float = 0.2       # on attention weights
    dropout_proj: float = 0.2       # after attention proj
    dropout_ffn: float = 0.2        # after FFN output
    dropout_emb: float = 0.0        # candidate site, after token + position embeddings
    dropout_ffn_hidden: float = 0.0 # candidate site, after the activation
    # Architecture switches
    proj: str = "learned"           # learned | identity | frozen_orthogonal | wide_linear
    proj_mult: int = 4              # width of wide_linear (n -> proj_mult*n -> n, no nonlinearity)
    activation: str = "relu"        # relu | gelu | silu | swiglu
    ffn_mult: int = 4
    norm: str = "layernorm"         # layernorm | rmsnorm | none
    norm_position: str = "pre"      # pre | post
    residual: bool = True
    # match the original exactly
    attn_scale_dim: str = "n_embedding"  # original scales scores by 1/sqrt(n_embedding); alt: "head_size"
    ln_f_calls: int = 2                  # original forward applies ln_f twice


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 500
    learning_rate: float = 3e-4
    eval_iters: int = 200
    seed: int = 1337
    data_path: str = str(Path(__file__).with_name("input.txt"))


def get_device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_data(path):
    with open(path, encoding="utf-8") as file:
        text = file.read()
    chars = sorted(list(set(text)))
    ctoi = {char: i for i, char in enumerate(chars)}
    itoc = {i: char for i, char in enumerate(chars)}
    encode = lambda s: [ctoi[c] for c in s]
    decode = lambda arr: ''.join([itoc[int(i)] for i in arr])
    data = torch.tensor(encode(text), dtype=torch.long)
    pivot = int(0.9*len(data))
    return data[:pivot], data[pivot:], len(chars), encode, decode


def make_norm(cfg):
    if cfg.norm == "layernorm":
        return nn.LayerNorm(cfg.n_embedding)
    if cfg.norm == "rmsnorm":
        return nn.RMSNorm(cfg.n_embedding)
    if cfg.norm == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm: {cfg.norm}")


def make_activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"unknown activation: {name}")


class Head(nn.Module):
    def __init__(self, cfg, head_size):
        super().__init__()
        self.scale = (cfg.n_embedding if cfg.attn_scale_dim == "n_embedding" else head_size)**(-0.5)
        self.key = torch.nn.Linear(cfg.n_embedding, head_size, bias=False)
        self.query = torch.nn.Linear(cfg.n_embedding, head_size, bias=False)
        self.value = torch.nn.Linear(cfg.n_embedding, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
        self.dropout = nn.Dropout(cfg.dropout_attn)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                             # (B, T, head_size)
        q = self.query(x)                           # (B, T, head_size)
        v = self.value(x)                           # (B, T, head_size)
        w = q@k.transpose(-2, -1) * self.scale      # (B, T, T)
        w = w.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        w = F.softmax(w, -1)
        w = self.dropout(w)
        return w@v                                  # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg, head_size):
        super().__init__()
        n = cfg.n_embedding
        self.heads = nn.ModuleList([Head(cfg, head_size) for _ in range(cfg.num_heads)])
        if cfg.proj == "learned":
            self.proj = nn.Linear(n, n)
        elif cfg.proj == "identity":                # strict lanes: each head writes only its own slice
            self.proj = nn.Identity()
        elif cfg.proj == "frozen_orthogonal":       # mixes lanes, but nothing is learned
            self.proj = nn.Linear(n, n)
            nn.init.orthogonal_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            self.proj.requires_grad_(False)
        elif cfg.proj == "wide_linear":             # n -> proj_mult*n -> n with no nonlinearity (collapse test)
            self.proj = nn.Sequential(nn.Linear(n, cfg.proj_mult*n), nn.Linear(cfg.proj_mult*n, n))
        else:
            raise ValueError(f"unknown proj: {cfg.proj}")
        self.dropout = nn.Dropout(cfg.dropout_proj)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], -1)
        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n = cfg.n_embedding
        self.swiglu = cfg.activation == "swiglu"
        if self.swiglu:                             # hidden = 2/3 * ffn_mult * n keeps the param count
            hidden = int(2 * cfg.ffn_mult * n / 3)
            self.gate = nn.Linear(n, hidden)
            self.up = nn.Linear(n, hidden)
            self.down = nn.Linear(hidden, n)
            self.hidden_dropout = nn.Dropout(cfg.dropout_ffn_hidden)
            self.dropout = nn.Dropout(cfg.dropout_ffn)
        else:
            # same layer order as the original, so parameter names (net.0, net.2) match by default
            layers = [nn.Linear(n, cfg.ffn_mult*n), make_activation(cfg.activation)]
            if cfg.dropout_ffn_hidden > 0:
                layers.append(nn.Dropout(cfg.dropout_ffn_hidden))
            layers += [nn.Linear(cfg.ffn_mult*n, n), nn.Dropout(cfg.dropout_ffn)]
            self.net = nn.Sequential(*layers)

    def forward(self, x):
        if self.swiglu:
            h = self.hidden_dropout(F.silu(self.gate(x)) * self.up(x))
            return self.dropout(self.down(h))
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        head_size = cfg.n_embedding//cfg.num_heads
        self.sa = MultiHeadAttention(cfg, head_size)
        self.ff = FeedForward(cfg)
        self.ln1 = make_norm(cfg)
        self.ln2 = make_norm(cfg)
        self.pre_norm = cfg.norm_position == "pre"
        self.residual = cfg.residual

    def forward(self, x):
        r = x if self.residual else 0
        if self.pre_norm:
            x = r + self.sa(self.ln1(x))
            r = x if self.residual else 0
            x = r + self.ff(self.ln2(x))
        else:                                       # post-norm: normalize after the residual add
            x = self.ln1(r + self.sa(x))
            r = x if self.residual else 0
            x = self.ln2(r + self.ff(x))
        return x


class BigramLanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embedding)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embedding)
        self.emb_dropout = nn.Dropout(cfg.dropout_emb) if cfg.dropout_emb > 0 else nn.Identity()
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = make_norm(cfg)
        self.cm_head = nn.Linear(cfg.n_embedding, cfg.vocab_size)

    # idx & targets are (B, T)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.emb_dropout(x)
        x = self.blocks(x)
        for _ in range(self.cfg.ln_f_calls):
            x = self.ln_f(x)
        logits = self.cm_head(x)                    # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, vocab_size = logits.shape
            logits = logits.view(B*T, vocab_size)
            targets = targets.view(B*T)
            """
            ℒ = −Σi qi log pi
            For a single correct class y, q is one-hot (q_y = 1, all others 0), so every term vanishes except one:
            ℒ = −log pi
            """
            loss = F.cross_entropy(logits, targets) # (B, T) losses but collapsed into mean of all B*T entries

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cropped = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cropped)
            probs = F.softmax(logits[:, -1, :], -1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.concat((idx, idx_next), dim=1)
        return idx


def get_batch(data, block_size, batch_size, device):
    index = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i+block_size] for i in index])
    y = torch.stack([data[i+1 : i+block_size+1] for i in index])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, tcfg, device):
    out = {}
    model.eval()
    for name, data in splits.items():
        losses = torch.zeros(tcfg.eval_iters)
        for k in range(tcfg.eval_iters):
            X, Y = get_batch(data, model.cfg.block_size, tcfg.batch_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean()
    model.train()
    return out


def train(mcfg=None, tcfg=None, device=None, attach=None):
    # attach: optional fn(model, optimizer) -> training observer with before_step() / after_step(step, loss)
    mcfg, tcfg, device = mcfg or ModelConfig(), tcfg or TrainConfig(), device or get_device()
    torch.manual_seed(tcfg.seed)
    train_data, val_data, vocab_size, encode, decode = load_data(tcfg.data_path)
    mcfg.vocab_size = vocab_size
    model = BigramLanguageModel(mcfg).to(device)
    splits = {'train': train_data, 'val': val_data}

    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.learning_rate)
    dbg = attach(model, optimizer) if attach else None
    for step in range(tcfg.max_iters):
        if step % tcfg.eval_interval == 0:
            losses = estimate_loss(model, splits, tcfg, device)
            print(f"loss at iteration {step}: {losses['train']:.4f} (train) | {losses['val']:.4f} (val)")

        xb, yb = get_batch(train_data, mcfg.block_size, tcfg.batch_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if dbg: dbg.before_step()
        optimizer.step()
        if dbg: dbg.after_step(step, loss)

    losses = estimate_loss(model, splits, tcfg, device)
    print(f"loss at iteration {tcfg.max_iters-1}: {losses['train']:.4f} (train) | {losses['val']:.4f} (val)")
    print(decode(model.generate(idx=torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=500)[0].tolist()))
    return model


if __name__ == '__main__':
    train()
