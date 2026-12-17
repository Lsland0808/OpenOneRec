from settings import *
import importlib, random, time
import torch
import numpy as np
from dataset import batches
from modeling_domain_lora import inject_domain_lora
from phase2_2.engine_utils import load_model_v100

sft = importlib.import_module("phase2_2.04_train_standard_lora")
l = BASE["lora"]


def create(mode, training=True):
    model, tok = load_model_v100(BASE["model_path"])
    model.requires_grad_(False)
    if training:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    if mode == "A4":
        inject_domain_lora(
            model, l["target_modules"], CFG["rank"], CFG["alpha"], l["lora_dropout"]
        )
    else:
        config = sft.LoraConfig(
            task_type=sft.TaskType.CAUSAL_LM,
            r=l["r"],
            lora_alpha=l["lora_alpha"],
            lora_dropout=l["lora_dropout"],
            target_modules=l["target_modules"],
            bias="none",
        )
        model = sft.get_peft_model(model, config)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model, tok


def params(model):
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def restore(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["revision"] == REV and state["weights"].keys() == params(model).keys(),
        path,
    )
    model.load_state_dict(state.pop("weights"), strict=False)
    return state


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def route(model, domain):
    if hasattr(model, "set_domain"):
        model.set_domain(domain)


def update(model, opt, scale, ds, collate, batch, micro):
    model.train()
    opt.zero_grad(set_to_none=True)
    count = sum(map(len, batch.values()))
    loss_sum = 0.0
    base = model if hasattr(model, "set_domain") else model.base_model.model
    for d, indices in batch.items():
        route(model, d)
        for i in range(0, len(indices), micro):
            block = indices[i : i + micro]
            x, mask, y = [v.cuda() for v in collate([ds[j] for j in block])]
            with torch.autocast("cuda", dtype=torch.float16):
                h = base.model(
                    input_ids=x, attention_mask=mask, use_cache=False
                ).last_hidden_state[:, :-1]
                target = y[:, 1:]
                valid = target != -100
                logits = base.lm_head(h[valid]).float()
                loss = (
                    torch.nn.functional.cross_entropy(logits, target[valid])
                    * len(block)
                    / count
                )
            require(torch.isfinite(loss).item(), "nonfinite loss")
            scale.scale(loss).backward()
            loss_sum += loss.item()
    scale.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params(model).values(), 1.0)
    prev = scale.get_scale()
    scale.step(opt)
    scale.update()
    return loss_sum, scale.get_scale() >= prev


def train(mode, smoke):
    seed = BASE["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root = CK / ("smoke" if smoke else "train") / mode
    root.mkdir(parents=True, exist_ok=True)
    if not smoke and (root / "done.json").exists():
        require(
            read(root / "done.json")["revision"] == REV and (root / "best.pt").exists(),
            root,
        )
        return
    model, tok = create(mode)
    meta = read(B / "outputs/token_meta.json")
    mapping = sft.FastPid2Sid(D / "processed/splits/active_pid2sid.parquet")
    ds = sft.BalancedVideoAdSFTDataset(D, mapping, tok, meta, BASE, seed)
    require(ds.v_count == ds.a_count == 115000, "train sample mismatch")
    collate = sft.make_collate_fn(meta["pad_token_id"])
    steps = batches(ds.samples, mode, seed)
    total = len(steps)
    interval = int(total * l["eval_every_fraction"])
    weights = params(model)
    count = sum(v.numel() for v in weights.values())
    require(
        count
        and all("lora_" in k or "gate_video" in k or "gate_ad" in k for k in weights),
        "unfrozen backbone",
    )
    print(mode, total, count)
    opt = torch.optim.AdamW(
        weights.values(), lr=l["lr"], weight_decay=l["weight_decay"], betas=(0.9, 0.95)
    )
    sched = sft.get_cosine_schedule_with_warmup(
        opt, int(total * l["warmup_ratio"]), total
    )
    scale = torch.amp.GradScaler("cuda")
    step, best, history, micro, elapsed = 0, -1, [], l["micro_batch_size"], 0
    last = root / "last.pt"
    if not smoke and last.exists():
        st = restore(model, last)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scale.load_state_dict(st["scaler"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state(st["gpu"])
        step, best, history, micro, elapsed = [
            st[k] for k in ("step", "best", "history", "micro", "elapsed")
        ]
    start = time.monotonic()
    retries = 0
    while step < (2 if smoke else total):
        try:
            loss, ok = update(model, opt, scale, ds, collate, steps[step], micro)
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise
            micro //= 2
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print("OOM retry", micro)
            continue
        if not ok:
            retries += 1
            require(retries <= 16, "gradient overflow")
            continue
        retries = 0
        sched.step()
        step += 1
        seconds = elapsed + time.monotonic() - start
        if step % 25 == 0 or step <= 2:
            print(
                mode,
                step,
                total,
                loss,
                seconds,
                torch.cuda.max_memory_allocated() / 2**30,
            )
        if smoke or step % interval == 0 or step == total:
            val = sft.quick_val_gauc(
                model,
                tok,
                meta,
                mapping,
                BASE,
                torch.device("cuda"),
                2 if smoke else 500,
                DOMAINS[mode],
                lambda d: route(model, d),
            )
            history.append(dict(step=step, **val))
            print(history[-1])
            if val["mean_gauc"] > best:
                best = val["mean_gauc"]
                atomic(root / "best.pt", dict(weights=weights, revision=REV, step=step))
        if (
            smoke
            or step % CFG["save_interval"] == 0
            or step % interval == 0
            or step == total
        ):
            atomic(
                last,
                dict(
                    revision=REV,
                    weights=weights,
                    step=step,
                    best=best,
                    history=history,
                    micro=micro,
                    elapsed=elapsed + time.monotonic() - start,
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    scaler=scale.state_dict(),
                    rng=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(),
                ),
            )
            if smoke:
                assert restore(model, last)["step"] == step
    write(
        root / "done.json",
        dict(
            revision=REV,
            steps=step,
            params=count,
            best=best,
            history=history,
            micro=micro,
            elapsed=elapsed + time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )


if __name__ == "__main__":
    train(sys.argv[1], "--smoke" in sys.argv)
