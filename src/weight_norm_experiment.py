"""
Weight-norm tracking experiment.

Reuses GrokTransformer and make_dataset from grok.py (unmodified), but adds
its own training loop that also logs total weight norm at every eval step,
so we can see whether weight shrinkage precedes/coincides with the
memorize -> generalize transition, as the weight-decay hypothesis predicts.
"""
import json
import time
import torch
import torch.nn.functional as F
from grok import make_dataset, GrokTransformer

WD_VALUES = [0.0, 1.0]
STEPS = 6000
EVAL_EVERY = 100
SEEDS = [0, 1, 2]

COMMON = dict(op="div", p=97, train_frac=0.5, batch_size=512,
              d_model=64, n_layers=2, n_heads=4, lr=1e-3)


def weight_norm(model):
    total = 0.0
    for p in model.parameters():
        total += (p.detach() ** 2).sum().item()
    return total ** 0.5


def run(weight_decay, seed):
    torch.manual_seed(seed)
    seqs, vocab_size, OP, EQ = make_dataset(COMMON["op"], COMMON["p"])
    n = seqs.shape[0]
    perm = torch.randperm(n)
    n_train = int(n * COMMON["train_frac"])
    train_data = seqs[perm[:n_train]]
    val_data = seqs[perm[n_train:]]

    model = GrokTransformer(vocab_size, seq_len=5, d_model=COMMON["d_model"],
                             n_layers=COMMON["n_layers"], n_heads=COMMON["n_heads"])
    opt = torch.optim.AdamW(model.parameters(), lr=COMMON["lr"],
                             weight_decay=weight_decay, betas=(0.9, 0.98))
    warmup = 10
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))

    bs = min(COMMON["batch_size"], train_data.shape[0])

    def eval_split(data):
        model.eval()
        with torch.no_grad():
            logits = model(data[:, :-1])
            answer_logits = logits[:, -1, :]
            targets = data[:, -1]
            loss = F.cross_entropy(answer_logits, targets)
            acc = (answer_logits.argmax(-1) == targets).float().mean().item()
        model.train()
        return loss.item(), acc

    hist = {"step": [], "train_acc": [], "val_acc": [], "weight_norm": []}
    model.train()
    t0 = time.time()
    for step in range(STEPS):
        ix = torch.randint(0, train_data.shape[0], (bs,))
        batch = train_data[ix]
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits[:, -1, :], batch[:, -1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % EVAL_EVERY == 0 or step == STEPS - 1:
            _, train_acc = eval_split(train_data)
            _, val_acc = eval_split(val_data)
            wn = weight_norm(model)
            hist["step"].append(step)
            hist["train_acc"].append(train_acc)
            hist["val_acc"].append(val_acc)
            hist["weight_norm"].append(wn)
            if step % (EVAL_EVERY * 10) == 0 or step == STEPS - 1:
                print(f"  wd={weight_decay} seed={seed} step={step:5d} "
                      f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} "
                      f"||w||={wn:.2f} ({time.time()-t0:.0f}s)")
    return hist


if __name__ == "__main__":
    all_results = {}
    for wd in WD_VALUES:
        for seed in SEEDS:
            key = f"wd_{wd}_seed_{seed}"
            print(f"\n=== {key} ===")
            all_results[key] = run(wd, seed)

    with open("weight_norm_results.json", "w") as f:
        json.dump(all_results, f)
    print("\nAll runs complete.")
