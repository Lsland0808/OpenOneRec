import json, torch, numpy as np, pyarrow.parquet as pq
from common import HERE, ASSET, CKROOT, DEVICE, P, clock, restore, save, write
from .dataset import Prefixes, inputs, tokens
from .model_adapter import make_model
from .logits_processor import PrefixTrie
from .sid_mapping import OFFSET, encode


def resources(mode):
    cfg = json.loads((HERE / f"configs/{mode}.json").read_text())
    return (
        cfg,
        np.load(ASSET / "mapping.npy", mmap_mode="r"),
        PrefixTrie(np.load(ASSET / "codes.npy")),
    )


def validation(domain, mapping):
    t = pq.read_table(P / f"track_a/{domain}_val_queries.parquet")
    rows = [
        (domain, *r)
        for r in zip(*[t[c].to_numpy() for c in ["uid", "hist_primary", "hist_aux"]])
    ]
    return rows, encode(mapping[t["pos_pid"].to_numpy()])


@torch.inference_mode()
def generate(model, rows, mapping, trie, mixed):
    model.eval()
    pred = model.generate32(inputs(rows, mapping, mixed), trie).cpu().numpy() - OFFSET
    assert pred.min() >= 0 and pred.max() < 8192
    return encode(pred)


def validate(model, groups, mapping, trie, mixed):
    scores = []
    for rows, gt in groups:
        pred = np.concatenate(
            [
                generate(model, rows[i : i + 32], mapping, trie, mixed)
                for i in range(0, len(rows), 32)
            ]
        )
        scores.append(
            float(
                ((pred[:, :20] == gt[:, None]) / np.log2(np.arange(2, 22)))
                .sum(1)
                .mean()
            )
        )
    print("validation ndcg@20", scores)
    return float(np.mean(scores))


def sample(sets, step):
    rng = np.random.default_rng([42, step])
    return [
        ds[int(i)]
        for ds in sets
        for i in rng.integers(ds.ends[-1], size=256 // len(sets))
    ]


def update(model, opt, mapping, batch, mixed, micro):
    model.train()
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, len(batch), micro):
        rows, targets = zip(*batch[i : i + micro])
        x = inputs(rows, mapping, mixed)
        labels = torch.as_tensor(tokens(mapping, np.asarray(targets)), device=DEVICE)
        loss = model.supervised(x, labels).loss * len(rows) / len(batch)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        total += loss.item()
    opt.step()
    return total


def train(mode, smoke=False):
    torch.manual_seed(42)
    cfg, mapping, trie = resources(mode)
    sets = [Prefixes(d) for d in cfg["domains"]]
    val = [validation(d, mapping) for d in cfg["domains"]]
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    ck = CKROOT / ("smoke" if smoke else mode)
    step, best, bad, micro = 0, -1.0, 0, 256
    mixed = mode == "mixed"
    if not smoke and (ck / "last.pt").exists():
        state = restore(ck / "last.pt", model, opt)
        step, best, bad, micro = [state[k] for k in ("step", "best", "bad", "micro")]
    t = clock()
    print(mode, "start", step, "parameters", sum(p.numel() for p in model.parameters()))
    while step < (12 if smoke else cfg["steps"]) and bad < cfg["patience"]:
        batch = sample(sets, step)
        try:
            loss = update(model, opt, mapping, batch, mixed, micro)
        except torch.cuda.OutOfMemoryError:
            if micro <= 1:
                raise
            micro //= 2
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print("retry microbatch", micro)
            continue
        step += 1
        if step <= 3 or step % 100 == 0:
            print(
                mode,
                step,
                loss,
                "elapsed",
                clock() - t,
                "peak MB",
                torch.cuda.max_memory_allocated() / 1e6,
            )
        if smoke:
            if step == 2:
                t = clock()
            continue
        if step % cfg["validation_interval"] == 0:
            metric = validate(model, val, mapping, trie, mixed)
            if metric > best:
                best, bad = metric, 0
                save(ck / "best.pt", model, opt, step=step, best=best)
            else:
                bad += 1
        if step % 1000 == 0:
            save(ck / "last.pt", model, opt, step=step, best=best, bad=bad, micro=micro)
    if smoke:
        seconds = (clock() - t) / 10
        save(ck / "test.pt", model, opt, step=step)
        assert restore(ck / "test.pt", model, opt)["step"] == step
        codes = np.load(ASSET / "codes.npy", mmap_mode="r")
        times = []
        for i in range(7):
            t = clock()
            pred = generate(
                model, val[0][0][32 * i : 32 * i + 32], mapping, trie, mixed
            )
            times.append(clock() - t)
            assert np.array_equal(codes[np.searchsorted(codes, pred)], pred)
        result = dict(
            seconds_step=seconds,
            beam_qps=192 / sum(times[1:]),
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
        )
        print(mode, result)
        write(ASSET / f"{mode}_smoke.json", result)
    else:
        write(
            ck / "done.json",
            dict(
                steps=step,
                best=best,
                micro=micro,
                peak_mb=torch.cuda.max_memory_allocated() / 1e6,
            ),
        )
