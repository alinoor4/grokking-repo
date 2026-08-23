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
    device=None,
    log_path=None,
    d_model=128,
    n_layers=2,
    n_heads=4,
):
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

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

    history = {"step": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    t0 = time.time()
    model.train()
    for step in range(steps):
        batch = get_batch(train_data, bs)
        logits = model(batch[:, :-1])
        answer_logits = logits[:, -1, :]
        targets = batch[:, -1]
        loss = F.cross_entropy(answer_logits, targets)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps - 1:
            train_loss, train_acc = eval_split(train_data)
            val_loss, val_acc = eval_split(val_data)
            history["step"].append(step)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            if step % (eval_every * 20) == 0 or step == steps - 1:
                elapsed = time.time() - t0
                print(f"step {step:6d} | train_acc {train_acc:.3f} | val_acc {val_acc:.3f} "
                      f"| train_loss {train_loss:.3f} | val_loss {val_loss:.3f} | {elapsed:.1f}s")

    if log_path:
        with open(log_path, "w") as f:
            json.dump(history, f)

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", default="div", choices=["add", "sub", "mul", "div"])
    parser.add_argument("--p", type=int, default=97)
    parser.add_argument("--train_frac", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "adam"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--log_path", default="history.json")
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    args = parser.parse_args()

    run_experiment(
        op=args.op, p=args.p, train_frac=args.train_frac, steps=args.steps,
        optimizer_name=args.optimizer, lr=args.lr, weight_decay=args.weight_decay,
        batch_size=args.batch_size, dropout=args.dropout, seed=args.seed,
        eval_every=args.eval_every, log_path=args.log_path,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
    )
