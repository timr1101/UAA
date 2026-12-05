"""Train, validate, and score channel-independent PatchTST on chronological benchmark splits."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patchtst.data import DATA_ROOT, FILES, origins
from models.patchtst import PatchTSTForecaster, REFERENCE_REVISION, reference_backbone
from models.samplers.conditional_residual_sampler import ConditionalResidualConfig


@dataclass(frozen=True)
class Settings:
    context: int = 336
    patch: int = 16
    stride: int = 8
    width: int = 128
    heads: int = 16
    ff: int = 256
    dropout: float = .2
    rate: float = .0001
    schedule: str = "type3"
    warmup: float = .3
    batch: int = 128


def settings(name):
    if name == "ILI":
        return Settings(104, 24, 2, 16, 4, 128, .3, .0025, "constant", .3, 16)
    if name in ("ETTh1", "ETTh2"):
        return Settings(width=16, heads=4, ff=128, dropout=.3)
    if name in ("ETTm1", "ETTm2"):
        return Settings(schedule="onecycle", warmup=.4)
    if name in ("Traffic", "Electricity"):
        return Settings(schedule="onecycle", warmup=.2, batch=24 if name == "Traffic" else 32)
    return Settings()


def build_model(cfg, root):
    spec = settings(cfg["dataset"])
    reference = reference_backbone(root, spec.context, cfg["horizon"], spec.patch, spec.stride, spec.width,
                                   spec.heads, spec.ff, spec.dropout)
    sampler_config = ConditionalResidualConfig(n_candidates=cfg["candidates"], n_basis=cfg["basis"],
            conv_channels=tuple(cfg["sampler_width"] for _ in cfg["kernels"]),
            conv_kernel_sizes=tuple(cfg["kernels"]), mlp_hidden_dims=(cfg["sampler_width"],))
    architecture = cfg.get("sampler", "conditional")
    if architecture not in ("conditional", "auxiliary"):
        raise ValueError(f"Unsupported sampler in checkpoint configuration: {architecture}")
    model = PatchTSTForecaster(reference, spec.context, cfg["position"], sampler_config)
    if architecture == "auxiliary":
        model.enable_supervision(max(1, round(spec.context * cfg["mask_fraction"])), cfg["aux_rank"])
    return model


def freeze_sampler(model, cfg, source):
    result = json.loads((source / "result.json").read_text())
    base = result["config"]
    fields = ("dataset", "horizon", "candidates", "basis", "kernels", "sampler_width")
    if any(cfg[key] != base[key] for key in fields) or cfg.get("sampler", "conditional") != base.get("sampler", "conditional"):
        raise ValueError("Frozen sampler belongs to a different architecture or dataset")
    if model.sampler is None:
        raise ValueError("A shared-sampler ablation requires a sampler")
    with (source / "best.pt").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != result["checkpoint_sha256"]:
            raise ValueError("Frozen sampler checkpoint digest mismatch")
    state = torch.load(source / "best.pt", weights_only=True, map_location="cpu")
    model.sampler.load_state_dict({name.removeprefix("sampler."): value
                                   for name, value in state.items() if name.startswith("sampler.")})
    model.sampler.requires_grad_(False)
    if getattr(model.sampler, "requires_embeddings", False):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.startswith("reference.backbone.W_P.") or name in ("reference.backbone.W_pos", "mask_embedding"):
                    param.copy_(state[name])
                    param.requires_grad_(False)
    return result["checkpoint_sha256"]


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def atomic_torch_save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


class TrainingProgress:
    """Commit an epoch together with its optimizer, random draws and best checkpoint."""
    def __init__(self, output, signature, device, model, optimizer, scheduler, mask_rng):
        self.path = output / "progress.pt"
        self.best = output / "best.pt"
        self.signature = signature
        self.device = device
        self.backend = None if device.type == "cpu" else torch.get_device_module(device)
        self.model, self.optimizer, self.scheduler, self.mask_rng = model, optimizer, scheduler, mask_rng

    def save(self, history, best_epoch, peak):
        atomic_torch_save(self.path, {
            "signature": self.signature, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None, "mask_rng": self.mask_rng.get_state(),
            "cpu_rng": torch.get_rng_state(), "device_rng": self.backend.get_rng_state(self.device) if self.backend else None,
            "history": history, "best_epoch": best_epoch, "best_weights": self.best.read_bytes() if best_epoch else None,
            "peak_allocated_bytes": peak,
        })

    def restore(self):
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["signature"] != self.signature:
            raise ValueError(f"Incompatible training configuration or data in {self.path}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler:
            self.scheduler.load_state_dict(state["scheduler"])
        self.mask_rng.set_state(state["mask_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if self.backend:
            self.backend.set_rng_state(state["device_rng"], self.device)
        if state["best_epoch"]:
            temp = self.best.with_suffix(".tmp")
            temp.write_bytes(state["best_weights"])
            temp.replace(self.best)
        atomic_json(self.path.parent / "history.json", state["history"])
        return state["history"], state["best_epoch"], state["peak_allocated_bytes"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Series:
    def __init__(self, root, cfg, device):
        name = cfg["dataset"]
        self.metadata = json.loads((root / f"{name}.json").read_text())
        values = np.load(root / f"{name}.npy")
        if list(values.shape) != self.metadata["shape"] or self.metadata["dataset"] != name:
            raise ValueError(f"Inconsistent data manifest for {name}")
        self.tensor = torch.from_numpy(np.ascontiguousarray(values.T)).to(device)
        self.channels = values.shape[1]
        self.context, self.horizon = settings(name).context, cfg["horizon"]
        self.context_offset = torch.arange(-self.context, 0, device=device)
        self.future_offset = torch.arange(self.horizon, device=device)
        self.ranges = {}

    def time_range(self, split):
        if split not in self.ranges:
            times = origins(self.metadata["split_ends"], self.context, self.horizon, split)
            self.ranges[split] = int(times[0]), len(times)
        return self.ranges[split]

    def indices(self, split, limit, seed, shuffle):
        _, length = self.time_range(split)
        total = length * self.channels
        rng = np.random.default_rng(seed)
        if 0 < limit < total:
            sample = rng.choice(total, limit, replace=False)
            return sample if shuffle else np.sort(sample)
        if shuffle:
            # Preserve whole multivariate windows for full-data training.
            return (rng.permutation(length)[:, None] * self.channels + np.arange(self.channels)).ravel()
        return np.arange(total)

    def batch(self, ids, split):
        first, _ = self.time_range(split)
        ids = torch.as_tensor(ids, device=self.tensor.device)
        channels = (ids % self.channels)[:, None]
        times = (first + ids // self.channels)[:, None]
        return self.tensor[channels, times + self.context_offset], self.tensor[channels, times + self.future_offset]


@torch.no_grad()
def evaluate(model, series, split, batch, limit=0, store_origins=False):
    model.eval()
    indices = series.indices(split, limit, 8901, False)
    sums = torch.zeros(2, dtype=torch.float64, device=series.tensor.device)
    per_origin = [] if store_origins else None
    for start in range(0, len(indices), batch):
        x, target = series.batch(indices[start:start + batch], split)
        error = (model(x) - target).float()
        per_example = torch.stack((error.square().mean(-1), error.abs().mean(-1)), -1)
        sums += per_example.double().sum(0)
        if store_origins:
            per_origin.append(per_example.cpu().numpy())
    mse, mae = (sums / len(indices)).tolist()
    if not np.isfinite([mse, mae]).all():
        raise FloatingPointError(f"Nonfinite {split} score")
    table = None
    if store_origins:
        table = np.concatenate(per_origin).reshape(-1, series.channels, 2).mean(1, dtype=np.float64)
    return {"mse": mse, "mae": mae, "channel_histories": len(indices)}, table


def fit(args):
    cfg = {k: v for k, v in vars(args).items() if k not in ("action", "data", "reference", "output", "device", "split", "resumable")}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "config.json"
    if meta_path.is_file():
        saved = json.loads(meta_path.read_text())
        # Older Conditional and Auxiliary receipts include this unused pilot setting.
        saved.pop("spread_factor", None)
        if saved != cfg:
            raise ValueError(f"Output already belongs to a different configuration: {out}")
    if (out / "result.json").exists():
        print(f"Completed fit already exists in {out}", flush=True)
        return
    atomic_json(meta_path, cfg)
    spec = settings(args.dataset)
    device = torch.device(args.device)
    set_seed(args.seed)
    series = Series(args.data, cfg, device)
    model = build_model(cfg, args.reference).to(device)
    frozen_digest = freeze_sampler(model, cfg, Path(args.freeze_from)) if args.freeze_from else None
    supervised = hasattr(model, "supervision")
    random_device = device if device.type == "cuda" else "cpu"
    mask_rng = torch.Generator(device=random_device).manual_seed(args.seed + 8191)
    rate = args.learning_rate or spec.rate
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    schedule = spec.schedule if args.schedule == "reference" else args.schedule
    total = len(series.indices("train", args.train_pairs, args.seed, True))
    batch = args.batch or spec.batch * series.channels
    # The published full-window trainer drops the last incomplete training batch.
    steps = total // batch if args.train_pairs == 0 else (total + batch - 1) // batch
    if not steps:
        raise ValueError("Fewer training histories than one batch")
    onecycle = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=rate, epochs=args.epochs,
            steps_per_epoch=steps, pct_start=spec.warmup) if schedule == "onecycle" else None
    if schedule != "onecycle" and args.schedule == "reference":
        # The upstream trainer constructs OneCycleLR for every schedule, setting epoch one's rate.
        optimizer.param_groups[0]["lr"] = rate / 25
    started = time.monotonic()
    best, best_epoch, history = float("inf"), 0, []
    checkpoint = out / "best.pt"
    peak = 0
    progress = None
    if getattr(args, "resumable", False):
        signature = [cfg, series.metadata["csv_sha256"], frozen_digest, REFERENCE_REVISION, str(torch.__version__), device.type]
        progress = TrainingProgress(out, signature, device, model, optimizer, onecycle, mask_rng)
        if progress.path.is_file():
            history, best_epoch, peak = progress.restore()
            if best_epoch:
                best = history[best_epoch - 1]["mse"]
            started -= history[-1]["seconds"]
        elif (out / "history.json").exists():
            raise ValueError(f"Previous epochs in {out} have no training-state checkpoint")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    count = total if args.train_pairs else steps * batch
    for epoch in range(len(history) + 1, args.epochs + 1):
        if best_epoch and epoch - 1 - best_epoch >= args.patience:
            break
        model.train()
        indices = series.indices("train", args.train_pairs, args.seed * 1009 + epoch, True)
        total_loss = torch.zeros((), device=device)
        diagnostics = torch.zeros(5, device=device) if supervised else None
        count = 0
        for step in range(steps):
            ids = indices[step * batch:(step + 1) * batch]
            x, target = series.batch(ids, "train")
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            forecast_loss = F.mse_loss(prediction, target)
            loss = forecast_loss
            if supervised:
                likelihood, values = model.auxiliary_loss(x, target, mask_rng)
                loss = likelihood if epoch <= args.pretrain_epochs else forecast_loss + args.aux_weight * likelihood
                diagnostics += values * len(ids)
            loss.backward()
            optimizer.step()
            if onecycle is not None:
                onecycle.step()
            total_loss += forecast_loss.detach() * len(ids)
            count += len(ids)
        if schedule in ("type3", "constant"):
            optimizer.param_groups[0]["lr"] = rate * (.9 ** max(epoch - 3, 0) if schedule == "type3" else 1)
        metrics, _ = evaluate(model, series, "validation", args.eval_batch, args.validation_pairs)
        timing = time.monotonic() - started
        record = {"epoch": epoch, "seconds": timing, "train_mse": total_loss.item() / count, **metrics}
        if supervised:
            names = ("nll_per_value", "effective_candidates", "history_spread", "scale", "effective_responsibilities")
            record["auxiliary_train"] = dict(zip(names, (diagnostics / count).tolist()))
            with torch.no_grad():
                subset = series.indices("validation", min(args.eval_batch, 256), 8191, False)
                vx, vy = series.batch(subset, "validation")
                val_rng = torch.Generator(device=random_device).manual_seed(947)
                _, values = model.auxiliary_loss(vx, vy, val_rng)
                record["auxiliary_validation"] = dict(zip(names, values.tolist()))
        history.append(record)
        print(json.dumps(record), flush=True)
        if epoch > args.pretrain_epochs and metrics["mse"] < best:
            best, best_epoch = metrics["mse"], epoch
            atomic_torch_save(checkpoint, model.state_dict())
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        if progress:
            progress.save(history, best_epoch, peak)
        atomic_json(out / "history.json", history)
    result = {"config": cfg, "reference_revision": REFERENCE_REVISION,
              "csv_sha256": series.metadata["csv_sha256"], "best_epoch": best_epoch,
              "validation": history[best_epoch - 1], "epochs_trained": len(history),
              "seconds": time.monotonic() - started, "train_pairs_per_epoch": count,
              "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "peak_allocated_bytes": peak,
              "torch": str(torch.__version__)}
    if frozen_digest:
        result["frozen_sampler_sha256"] = frozen_digest
    with checkpoint.open("rb") as stream:
        result["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    atomic_json(out / "result.json", result)


def score(args):
    result = json.loads((args.output / "result.json").read_text())
    cfg = result["config"]
    model = build_model(cfg, args.reference).to(args.device)
    checkpoint = args.output / "best.pt"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != result["checkpoint_sha256"]:
            raise ValueError("Best checkpoint digest mismatch")
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=args.device))
    series = Series(args.data, cfg, args.device)
    if series.metadata["csv_sha256"] != result["csv_sha256"]:
        raise ValueError("Scoring dataset differs from the fitted dataset")
    metrics, table = evaluate(model, series, args.split, args.eval_batch, store_origins=True)
    np.save(args.output / f"{args.split}_by_origin.npy", table)
    atomic_json(args.output / f"{args.split}.json", {**metrics, "origins": len(table),
                "split": args.split, "checkpoint_sha256": result["checkpoint_sha256"]})
    print(metrics, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "score"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA_ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resumable", action="store_true", help="Save and resume complete training state at each epoch.")
    p.add_argument("--dataset", choices=FILES, default="ETTh1")
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--position", choices=("standard", "input", "uaa", "full"), default="standard")
    p.add_argument("--sampler", choices=("conditional", "auxiliary"), default="conditional")
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument("--basis", type=int, default=4)
    p.add_argument("--sampler-width", type=int, default=24)
    p.add_argument("--kernels", type=int, nargs="+", default=[4, 8])
    p.add_argument("--mask-fraction", type=float, default=.1)
    p.add_argument("--aux-weight", type=float, default=.1)
    p.add_argument("--aux-rank", type=int, default=0)
    p.add_argument("--pretrain-epochs", type=int, default=0)
    p.add_argument("--freeze-from", help="Freeze a fitted sampler and its input embedding for a matched position ablation.")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch", type=int, default=0, help="Channel histories per training update. Zero uses the upstream window batch.")
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--train-pairs", type=int, default=0, help="Uniform window-channel samples per epoch. Zero uses every training window.")
    p.add_argument("--validation-pairs", type=int, default=0, help="Fixed sample for checkpoint selection. Zero uses all validation windows.")
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--schedule", choices=("reference", "constant", "onecycle"), default="reference")
    p.add_argument("--split", choices=("test", "validation"), default="validation")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "fit":
        if min(args.horizon, args.patience, args.epochs, args.eval_batch) <= 0 or min(args.train_pairs, args.validation_pairs, args.batch) < 0:
            p.error("Invalid training or evaluation limits")
        if not 0 <= args.pretrain_epochs < args.epochs or not 0 < args.mask_fraction < 1 or args.aux_weight < 0:
            p.error("Invalid auxiliary training settings")
        if args.pretrain_epochs and "auxiliary" not in args.sampler:
            p.error("Pretraining requires an auxiliary sampler")
        fit(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
