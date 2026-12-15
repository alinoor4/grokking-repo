"""
Reproduction of "Grokking: Generalization Beyond Overfitting on Small
Algorithmic Datasets" (Power, Burda, Edwards, Babuschkin, Misra, 2022).

Trains a small decoder-only transformer on binary operation tables
(e.g. a / b mod 97) and tracks train/val accuracy over optimization steps.
"""
import argparse
import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Dataset: binary operation tables
# ---------------------------------------------------------------------------

def make_dataset(op: str, p: int = 97):
    """Builds all (a, b, c) triples for a ◦ b = c (mod p), plus the token
    vocabulary. Tokens: 0..p-1 are the residues, then special tokens for
    the operator, '=', and (unused) padding."""

    pairs = []
    if op == "add":
        for a in range(p):
            for b in range(p):
                pairs.append((a, b, (a + b) % p))
    elif op == "sub":
        for a in range(p):
            for b in range(p):
                pairs.append((a, b, (a - b) % p))
    elif op == "div":
        # x / y mod p, y != 0 -> x * y^{-1} mod p
        for a in range(p):
            for b in range(1, p):
                c = (a * pow(b, p - 2, p)) % p
                pairs.append((a, b, c))
    elif op == "mul":
        for a in range(p):
            for b in range(p):
                pairs.append((a, b, (a * b) % p))
    else:
        raise ValueError(f"unknown op {op}")

    # vocab: [0..p-1] residues, p = OP token, p+1 = EQ token
    OP, EQ = p, p + 1
    vocab_size = p + 2

    seqs = []
    for a, b, c in pairs:
        seqs.append([a, OP, b, EQ, c])
    seqs = torch.tensor(seqs, dtype=torch.long)
    return seqs, vocab_size, OP, EQ


# ---------------------------------------------------------------------------
# Model: small decoder-only transformer (per paper: 2 layers, width 128, 4 heads)
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x, causal_mask):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class GrokTransformer(nn.Module):
    def __init__(self, vocab_size, seq_len=5, d_model=128, n_layers=2, n_heads=4, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.seq_len = seq_len

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        causal_mask = torch.triu(torch.ones(T, T, device=idx.device), diagonal=1).bool()
        for blk in self.blocks:
            x = blk(x, causal_mask)
        x = self.ln_f(x)
        return self.head(x)  # (B, T, vocab)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

_TOP_LEVEL = {"tok_emb": "embedding", "pos_emb": "positional", "ln_f": "layernorm", "head": "head"}
_IN_BLOCK = {"attn": "attention", "mlp": "mlp", "ln1": "layernorm", "ln2": "layernorm"}


def group_of(name: str) -> str:
    """Map a GrokTransformer parameter name to its group; fail loudly on anything unknown."""
    parts = name.split(".")
    if parts[0] in _TOP_LEVEL:
        return _TOP_LEVEL[parts[0]]
    if parts[0] == "blocks" and len(parts) > 2 and parts[2] in _IN_BLOCK:
        return _IN_BLOCK[parts[2]]
    raise KeyError(f"parameter {name!r} has no group")


@torch.no_grad()
def group_norms(model):
    """Total L2 norm and per-group L2 norms (accumulated in float64)."""
    sq = {}
    for name, p in model.named_parameters():
        g = group_of(name)
        sq[g] = sq.get(g, 0.0) + float(p.detach().double().pow(2).sum())
    return sum(sq.values()) ** 0.5, {g: v ** 0.5 for g, v in sq.items()}


@torch.no_grad()
def project_total_norm_(model, target: float) -> None:
    """Rescale every parameter by one scalar so the total L2 norm equals target."""
    total = float(torch.sqrt(sum(p.detach().double().pow(2).sum() for p in model.parameters())))
    for p in model.parameters():
        p.mul_(target / total)


def decay_factor(step: int, lr: float, wd: float, warmup: int = 10) -> float:
    """Factor by which AdamW's decoupled decay alone has shrunk a weight by logged step `step`.
    Logged step s is recorded after s+1 optimizer steps; optimizer step k uses lr*min(1, (k+1)/warmup)."""
    f = 1.0
    for k in range(step + 1):
        f *= 1.0 - lr * min(1.0, (k + 1) / warmup) * wd
    return f


def update_streak(streak: int, val_acc: float, threshold: float) -> int:
    """Number of consecutive evals so far with val_acc >= threshold (early-stopping counter)."""
    return streak + 1 if val_acc >= threshold else 0


def run_experiment(
    op="div",
    p=97,
    train_frac=0.5,
    steps=10000,
    optimizer_name="adamw",
    lr=1e-3,
    weight_decay=1.0,
    batch_size=512,
    dropout=0.0,
    seed=0,
    eval_every=50,
    device="cpu",
    log_path=None,
    d_model=128,
    n_layers=2,
    n_heads=4,
    norm_alpha=None,
    early_stop_patience=None,
    early_stop_threshold=0.99,
    verbose=True,
):
    torch.manual_seed(seed)

    seqs, vocab_size, OP, EQ = make_dataset(op, p)
    n = seqs.shape[0]
    perm = torch.randperm(n)
    n_train = int(n * train_frac)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    train_data = seqs[train_idx].to(device)
    val_data = seqs[val_idx].to(device)

    model = GrokTransformer(vocab_size, seq_len=5, d_model=d_model, n_layers=n_layers,
                             n_heads=n_heads, dropout=dropout).to(device)

    # Draws no random numbers, so the RNG stream stays identical to v1.
    init_total, init_groups = group_norms(model)
    target_norm = None if norm_alpha is None else norm_alpha * init_total
    if target_norm is not None:
        project_total_norm_(model, target_norm)

    if optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                 betas=(0.9, 0.98))
    elif optimizer_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98))
    else:
        raise ValueError(optimizer_name)

    warmup_steps = 10
    def lr_lambda(step):
        return min(1.0, (step + 1) / warmup_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    bs = min(batch_size, train_data.shape[0])

    def get_batch(data, bs):
        ix = torch.randint(0, data.shape[0], (bs,))
        return data[ix]

    def eval_split(data):
        model.eval()
        with torch.no_grad():
            logits = model(data[:, :-1])
            # predict the last token (the answer 'c') from position 3 (index of '=')
            answer_logits = logits[:, -1, :]  # prediction for c, at position of EQ
            targets = data[:, -1]
            loss = F.cross_entropy(answer_logits, targets)
            preds = answer_logits.argmax(-1)
            acc = (preds == targets).float().mean().item()
        model.train()
        return loss.item(), acc

    history = {"step": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "weight_norm": [], "group_norms": {g: [] for g in init_groups}, "decay_factor": []}
    t0 = time.time()
    decay, streak, steps_run = 1.0, 0, steps
    model.train()
    for step in range(steps):
        batch = get_batch(train_data, bs)
        logits = model(batch[:, :-1])
        answer_logits = logits[:, -1, :]
        targets = batch[:, -1]
        loss = F.cross_entropy(answer_logits, targets)

        lr_used = opt.param_groups[0]["lr"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if optimizer_name == "adamw":
            decay *= 1.0 - lr_used * weight_decay
        if target_norm is not None:
            project_total_norm_(model, target_norm)

        if step % eval_every == 0 or step == steps - 1:
            train_loss, train_acc = eval_split(train_data)
            val_loss, val_acc = eval_split(val_data)
            total, groups = group_norms(model)
            history["step"].append(step)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["weight_norm"].append(total)
            for g, v in groups.items():
                history["group_norms"][g].append(v)
            history["decay_factor"].append(decay)
            if verbose and (step % (eval_every * 20) == 0 or step == steps - 1):
                elapsed = time.time() - t0
                print(f"step {step:6d} | train_acc {train_acc:.3f} | val_acc {val_acc:.3f} "
                      f"| train_loss {train_loss:.3f} | val_loss {val_loss:.3f} | {elapsed:.1f}s")
            streak = update_streak(streak, val_acc, early_stop_threshold)
            if early_stop_patience is not None and streak >= early_stop_patience:
                steps_run = step + 1
                break

    result = {
        "history": history,
        "init": {"weight_norm": init_total, "group_norms": init_groups},
        "target_norm": target_norm,
        "steps_run": steps_run,
        "stopped_early": steps_run < steps,
        "seconds": time.time() - t0,
    }
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(result, f)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", default="div", choices=["add", "sub", "mul", "div"])
    parser.add_argument("--p", type=int, default=97)
    parser.add_argument("--train_frac", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "adam"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--log_path", default=None)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--norm_alpha", type=float, default=None,
                        help="pin the total weight norm at alpha x its initial value")
    parser.add_argument("--early_stop_patience", type=int, default=None,
                        help="stop after this many consecutive evals with val_acc >= 0.99")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    run_experiment(
        op=args.op, p=args.p, train_frac=args.train_frac, steps=args.steps,
        optimizer_name=args.optimizer, lr=args.lr, weight_decay=args.weight_decay,
        batch_size=args.batch_size, dropout=args.dropout, seed=args.seed,
        eval_every=args.eval_every, log_path=args.log_path,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        norm_alpha=args.norm_alpha, early_stop_patience=args.early_stop_patience,
    )
