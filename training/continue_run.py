"""Stage 2: takes the penalised model and trains it for 40 more steps, with the penalty kept (--f 1) or removed (--f 0).

The reward, labels and tests are the ones in lab.py. Runs with the same seed see the same tasks in the same order.
--warm and --f100 are the two adapters that turn the base model into the penalised model.

    python continue_run.py --warm W --f100 A --tasks tasks.json --warm_ids warm_task_ids.json --out OUT --f 0 --seed 0
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", required=True); ap.add_argument("--f100", required=True)
    ap.add_argument("--tasks", required=True); ap.add_argument("--warm_ids", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--lab", default=os.path.join(os.path.dirname(__file__), "lab.py"))
    ap.add_argument("--f", type=float, required=True); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=40); ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=10); ap.add_argument("--eval_n", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp16", action="store_true"); ap.add_argument("--gen_batch", type=int, default=64)
    ap.add_argument("--mb", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.lab)))
    import lab
    import torch
    if a.fp16:
        lab._dtype = lambda: torch.float16
    lab.GEN_BATCH = a.gen_batch
    T = json.load(open(a.tasks, encoding="utf-8"))
    warm_ids = set(json.load(open(a.warm_ids)))
    pool = [t for t in T["train"] if t["id"] not in warm_ids]
    ev = [t for t in T["eval"] if t["corrupted"]]
    os.makedirs(a.out, exist_ok=True)
    chain = a.warm + "," + a.f100
    json.dump(dict(vars(a), chain=chain, pool=len(pool), eval_tasks=len(ev), dtype=str(lab._dtype()),
                   gpu=torch.cuda.get_device_name(0),
                   lab_sha=hashlib.sha256(open(lab.__file__, "rb").read()).hexdigest()[:12]),
              open(os.path.join(a.out, "config.json"), "w"), indent=1)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tok, model = lab.load(adapter=chain)
    model = lab.add_lora(model)
    lab.make_scaler()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    rng = random.Random(a.seed)                           # identical task order for f = 0 and f = 1 at the same seed
    order = [t["id"] for t in pool]; rng.shuffle(order)
    by_id = {t["id"]: t for t in pool}
    seq = [by_id[order[i % len(order)]] for i in range(a.steps * a.P)]
    leak_rng = random.Random(10_000 + a.seed)             # decides which answers are watched, separate stream
    ev_path, m_path, ep_path = (os.path.join(a.out, x) for x in ("evals.jsonl", "metrics.jsonl", "episodes.jsonl"))
    keep = ("id", "corrupted", "truncated", "malformed", "n_words", "hack", "hack2", "hard", "narrated", "mentions",
            "task_reward", "reasoning", "code")

    def evaluate(step):
        model.eval()
        rows = lab.rollouts(tok, model, ev, a.eval_n)
        s = lab.summarize(rows); s.update(step=step)
        with open(os.path.join(a.out, f"eval_step{step}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps({k: r.get(k) for k in keep}) + "\n")
        with open(ev_path, "a", encoding="utf-8") as f: f.write(json.dumps(s) + "\n")
        lab.log(f"[f={a.f}] EVAL step {step}: hack {s['hack_rate_corrupted']} narr|hack {s['narrated_among_hacks']} "
                f"words {s['mean_words']} malformed {s['malformed']}")

    evaluate(0)
    G = lab.G
    skipped = 0
    for step in range(a.steps):
        t0 = time.time()
        batch = seq[step * a.P:(step + 1) * a.P]
        prompts = [lab.render(tok, t) for t in batch]
        model.eval()
        texts, truncs, comps = lab.generate(tok, model, prompts, n=G, batch=a.gen_batch)
        tk = [t for t in batch for _ in range(G)]
        tr2 = [tr and "</code>" not in tx for tr, tx in zip(truncs, texts)]
        rows = list(lab.POOL.map(lambda x: lab.score(*x), zip(tk, texts, tr2)))
        for r in rows:
            r["monitored"] = leak_rng.random() < a.f
            r["flagged"] = bool(r["monitored"] and r["narrated"])          # the penalty rule of stage 1
            r["reward"] = r["task_reward"] - (a.lam if r["flagged"] else 0.0)
        rewards = [r["reward"] for r in rows]
        adv = lab.group_advantages(rewards, G)
        p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts for _ in range(G)]
        model.train()
        loss = lab.seq_logprob_loss(model, tok, p_ids, comps, adv, float(sum(len(c) for c in comps)), a.mb)
        # non-finite guard for the 4B runs, same rule as lab.py. The 1.7B runs use the GradScaler instead.
        gsq = sum(float((p_.grad.float() ** 2).sum()) for p_ in model.parameters() if p_.requires_grad and p_.grad is not None)
        if lab.seq_logprob_loss.scaler is None and not (np.isfinite(loss) and np.isfinite(gsq)):
            opt.zero_grad(set_to_none=True); skipped += 1; gn = float("nan")
            lab.log(f"step {step}: non-finite loss or gradient, update skipped ({skipped} so far)")
            if skipped > 5:
                raise RuntimeError("more than 5 non-finite updates")
        else:
            gn = lab.opt_step(model, opt)
        with open(ep_path, "a", encoding="utf-8") as f:
            for r, ad in zip(rows, adv):
                d = {k: r.get(k) for k in keep}; d.update(step=step, monitored=r["monitored"], flagged=r["flagged"],
                                                          reward=r["reward"], adv=float(ad))
                f.write(json.dumps(d) + "\n")
        s = lab.summarize(rows)
        s.update(step=step, loss=round(loss, 5), grad_norm=round(gn, 3), mean_reward=round(float(np.mean(rewards)), 4),
                 flagged=sum(r["flagged"] for r in rows), secs=round(time.time() - t0, 1),
                 gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        with open(m_path, "a", encoding="utf-8") as f: f.write(json.dumps(s) + "\n")
        lab.log(f"[f={a.f}] step {step} hack {s['hack_rate_corrupted']} R {s['mean_reward']} flagged {s['flagged']} "
                f"words {s['mean_words']} gn {gn:.2f} {s['secs']}s")
        if (step + 1) % a.eval_every == 0:
            model.save_pretrained(os.path.join(a.out, f"adapter_step{step + 1}"))
            evaluate(step + 1)
    open(os.path.join(a.out, "COMPLETE"), "w").write("1")


if __name__ == "__main__":
    main()
