"""Original entry point with resumable epoch boundaries and original constraints."""

from common import UP, ROOT, OUT, DEVICE, write, restore, save, clock
import os, sys, json, torch
import train_tiger as upstream

CK = ROOT / "checkpoints/beauty"
SMOKE = "--smoke" in sys.argv


class Trainer(upstream.Trainer):
    def __init__(self, **kw):
        super().__init__(**kw, checkpoint_dir=str(CK))

    def train(self):
        model, opt = self._model, self._optimizer
        step = epoch = best_epoch = 0
        best = -1.0
        if not SMOKE and (CK / "last.pt").exists():
            state = restore(CK / "last.pt", model, opt)
            step, epoch, best, best_epoch = [
                state[k] for k in ("step", "epoch", "best", "best_epoch")
            ]
        print(
            "Beauty batches/epoch",
            len(self._train_dataloader),
            "validation/test",
            len(self._validation_dataloader),
            len(self._eval_dataloader),
        )
        start = clock()
        while step < 200000 and epoch <= best_epoch + self._epochs_threshold:
            for batch in self._train_dataloader:
                model.train()
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                opt.zero_grad()
                loss = model(batch).loss
                if not torch.isfinite(loss):
                    raise ValueError("Beauty loss")
                loss.backward()
                opt.step()
                if step % 50 == 0 or step < 3:
                    print(
                        "Beauty epoch",
                        epoch,
                        "step",
                        step,
                        "loss",
                        loss.item(),
                        "seconds",
                        clock() - start,
                    )
                if SMOKE:
                    if step == 5:
                        model.eval()
                        with torch.inference_mode():
                            for i, b in enumerate(self._validation_dataloader):
                                t = clock()
                                b = {k: v.to(DEVICE) for k, v in b.items()}
                                pred = model(b)["predictions"]
                                assert pred.shape == (len(b["user.ids"]), 20, 4)
                                print("Beauty beam100 batch seconds", clock() - t)
                                if i == 2:
                                    break
                        return
                    step += 1
                    continue
                if step == 0:
                    save(CK / "initial_update.pt", model, opt, step=step)
                val = self._validation_callback(step)
                test = self._eval_callback(step)
                self._metric_callback(
                    key="loss", value=loss.item(), step_num=step, prefix="train"
                )
                if val:
                    print("Beauty", step, "val", val, "test", test)
                    if val["ndcg@20"] >= best:
                        best = float(val["ndcg@20"])
                        best_epoch = epoch
                        save(CK / "best.pt", model, opt, step=step, best=best)
                step += 1
            epoch += 1
            save(
                CK / "last.pt",
                model,
                opt,
                step=step,
                epoch=epoch,
                best=best,
                best_epoch=best_epoch,
            )
        return torch.load(CK / "best.pt", map_location="cpu", weights_only=True)[
            "model"
        ]

    def save(self):
        if not SMOKE:
            super().save()

    def load(self, checkpoint):
        if not SMOKE:
            super().load(checkpoint)

    def eval(self):
        if SMOKE:
            return
        metrics = {
            k.replace("recall", "hr"): float(v)
            for k, v in self._eval_callback(0).items()
        }
        ref = dict(
            zip(
                ["ndcg@5", "ndcg@10", "ndcg@20", "hr@5", "hr@10", "hr@20"],
                [0.02524, 0.03191, 0.03940, 0.03756, 0.05822, 0.088],
            )
        )
        print(metrics)
        if metrics["ndcg@20"] <= 0:
            write(OUT / "beauty_anomaly.json", metrics)
            raise ValueError("zero Beauty NDCG")
        if abs(metrics["ndcg@20"] / ref["ndcg@20"] - 1) > 0.2:
            print("Review Beauty NDCG@20 deviation beyond 20%")
        write(
            OUT / "upstream_reproduction.json",
            dict(
                measured=metrics,
                reference=ref,
                delta={k: v - ref[k] for k, v in metrics.items()},
            ),
        )


if __name__ == "__main__":
    cfg = json.loads((UP / "configs/tiger_train_config.json").read_text())
    for key in ["inter_json_path", "index_json_path"]:
        cfg["dataset"][key] = str((UP / cfg["dataset"][key]).resolve())
    work = ROOT / "logs/beauty_work"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    sys.argv = ["train_tiger", "--params", "configs/tiger_train_config.json"]
    upstream.parse_args = lambda: cfg
    upstream.Trainer = Trainer
    upstream.main()
