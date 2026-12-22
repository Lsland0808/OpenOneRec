import sys, os, random, hashlib, time, math
from pathlib import Path
from collections import Counter
import torch, numpy as np
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase4_2"))
from settings import ROOT, CK, REV, BASE, B, D, require, read, write
from train import create, params, atomic, sft
from prepare_priors import mapping
from scoring import tokens, score
from pairs import dataset

PARENT = "f085322979669bf7a12c90a7ccc487d91fce3abc"
A4 = CK / "train/A4/best.pt"
R = ROOT.parent / "Phase4-3"
OUT = R / "outputs"
CACHE = R / "cache" / REV
META = read(B / "outputs/token_meta.json")


def load(model, path, revision):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["revision"] == revision
        and state["weights"].keys() == params(model).keys(),
        path,
    )
    require(
        all(v.isfinite().all() for v in state["weights"].values()), "invalid weights"
    )
    model.load_state_dict(state.pop("weights"), strict=False)
    return state


def prompt(t, m, r):
    l = BASE["lora"]
    if r["domain"] == "ad":
        s = sft.build_native_ad_prompt(
            m,
            r["aux"],
            r["primary"],
            max_lv=l["train_ad_max_lv"],
            max_ad=l["train_ad_max_ad"],
        )
    else:
        s = sft.build_native_video_prompt(
            m, r["primary"], max_hist=l["train_video_max_hist"]
        )
    return sft.truncate_prompt_ids_keep_tail(
        t.encode(s, add_special_tokens=False), l["max_seq_len"] - 6
    )


def logps(model, ids, paths):
    x = torch.tensor([ids + list(p) for p in paths], device="cuda")
    h = model.model(input_ids=x[:, :-1], use_cache=False).last_hidden_state[:, -5:]
    logits = model.lm_head(h).float()
    return (
        -F.cross_entropy(logits.flatten(0, 1), x[:, -5:].reshape(-1), reduction="none")
        .view(-1, 5)
        .sum(-1)
    )


def objective(lp, ref, weight):
    margin = (lp[0] - lp[1]) - (ref[0] - ref[1])
    return -weight * F.logsigmoid(0.1 * margin) - 0.1 * lp[0] / 5


@torch.no_grad()
def mine(model, tok, m, r):
    model.set_domain(r["domain"])
    ids = prompt(tok, m, r)
    pids = [r["positive"], r["normal"]] + (
        [r["explicit"]] if r["explicit"] is not None else r["hard"]
    )
    paths = tokens(m, pids, META)
    with model.use_ref_lora(), torch.autocast("cuda", dtype=torch.float16):
        ll = score(model, ids, paths)[0]
        j = int(ll[2:].argmax()) + 2
        sel = [paths[k] for k in (0, 1, j)]
        ref = logps(model, ids, sel).tolist()
    require(
        all(math.isfinite(x) for x in ref) and sel[0] not in sel[1:], "invalid pair"
    )
    source = (
        "explicit"
        if r["explicit"] is not None
        else ("near" if j - 2 < r["near"] else "random_hard")
    )
    return dict(
        d=r["domain"],
        index=r["index"],
        uid=r["uid"],
        ids=ids,
        paths=sel,
        ref=ref,
        pids=[pids[k] for k in (0, 1, j)],
        source=source,
    )


def prepare(model, tok, m, smoke):
    model.eval()
    model.snapshot_ref_lora()
    f = CACHE / "requests.pt"
    if not f.exists():
        atomic(f, dataset(D, m))
    raw = torch.load(f, weights_only=True)
    allpairs = []
    for i in range(0, 128 if smoke else len(raw), 128):
        file = CACHE / f"ref_{i}.pt"
        if not file.exists():
            chunk = [mine(model, tok, m, r) for r in raw[i : i + 128]]
            atomic(file, chunk)
        chunk = torch.load(file, weights_only=True)
        require(
            [(x["d"], x["index"]) for x in chunk]
            == [(r["domain"], r["index"]) for r in raw[i : i + 128]],
            "request drift",
        )
        allpairs.extend(chunk)
        if i % 1024 == 0:
            print("reference", len(allpairs), len(raw))
    counts = Counter(x["d"] + "_" + x["source"] for x in allpairs)
    write(
        OUT / ("smoke_pairs.json" if smoke else "pairs.json"),
        dict(
            counts=counts,
            total=len(allpairs),
            seed=42,
            revision=REV,
            parent=PARENT,
            a4=hashlib.sha256(A4.read_bytes()).hexdigest(),
        ),
    )
    return allpairs


def run(group, smoke):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    CACHE.mkdir(parents=True, exist_ok=True)
    folder = R / "checkpoints" / REV / ("smoke" if smoke else "train") / group
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "final.pt"
    model, tok = create("A4")
    if done.exists():
        state = load(model, done, REV)
        require(state["group"] == group and state["step"] == state["total"] > 0, done)
        return
    load(model, A4, PARENT)
    pairs = prepare(model, tok, mapping(), smoke)
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0
    weights = params(model)
    require(sum(v.numel() for v in weights.values()) == 52298120, "unexpected A4")
    opt = torch.optim.AdamW(weights.values(), lr=5e-6, betas=(0.9, 0.95))
    total = math.ceil(len(pairs) / 16)
    sched = sft.get_cosine_schedule_with_warmup(opt, max(1, round(0.03 * total)), total)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    last = folder / "last.pt"
    start = 0
    if last.exists():
        state = load(model, last, REV)
        require(state["total"] == total and state["group"] == group, "resume mismatch")
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scale"])
        start = state["step"]
        del state
    idx = 1 if group == "D1" else 2
    for step in range(start + 1, total + 1):
        batch = pairs[(step - 1) * 16 : step * 16]
        for attempt in range(8):
            opt.zero_grad(set_to_none=True)
            loss_sum = 0
            for row in batch:
                model.set_domain(row["d"])
                with torch.autocast("cuda", dtype=torch.float16):
                    lp = logps(model, row["ids"], [row["paths"][k] for k in (0, idx)])
                ref = [row["ref"][k] for k in (0, idx)]
                w = 1.2 if group == "D2" and row["d"] == "ad" else 1.0
                loss = objective(lp, ref, w) / len(batch)
                require(torch.isfinite(loss).item(), "nonfinite loss")
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(weights.values(), 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                require(torch.isfinite(norm) and norm > 0, "gradient")
                break
        else:
            raise RuntimeError("fp16 overflow")
        sched.step()
        if step == 1 or step % 10 == 0 or smoke or step == total:
            print(
                group,
                "smoke",
                smoke,
                step,
                total,
                "loss",
                loss_sum,
                "norm",
                norm.item(),
                "peak_GiB",
                torch.cuda.max_memory_allocated() / 2**30,
            )
        if step % 100 == 0 or step == total:
            state = dict(
                group=group,
                revision=REV,
                parent=PARENT,
                step=step,
                total=total,
                weights={k: v.detach().cpu() for k, v in weights.items()},
            )
            require(
                all(v.isfinite().all() for v in state["weights"].values()), "weights"
            )
            if step == total:
                atomic(done, state)
            else:
                atomic(
                    last,
                    dict(
                        **state,
                        opt=opt.state_dict(),
                        sched=sched.state_dict(),
                        scale=scaler.state_dict(),
                    ),
                )


if __name__ == "__main__":
    run(sys.argv[1], "--smoke" in sys.argv)
