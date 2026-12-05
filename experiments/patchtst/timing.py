"""Benchmark complete multivariate forecasts on one CUDA device in counterbalanced blocks."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from experiments.patchtst.data import DATA_ROOT, FILES
from experiments.patchtst.run import Series, atomic_json, build_model, set_seed, settings


def telemetry():
    fields = "clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used"
    out = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    gpu = out.stdout.strip().splitlines()
    return {"gpu": dict(zip(fields.split(","), gpu[0].split(", "))) if gpu else {},
            "host_load": list(os.getloadavg()), "monotonic": time.monotonic()}


def profile_training(cfg, model, series, batch):
    ids = series.indices("train", batch, 218, True)
    optimizer = torch.optim.Adam(model.parameters())
    model.train()
    x, y = series.batch(ids, "train")
    samples = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        if hasattr(model, "supervision"):
            aux, _ = model.auxiliary_loss(x, y)
            loss = loss + cfg.get("aux_weight", .1) * aux
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        if i >= 2:
            samples.append(time.perf_counter() - start)
    return {"channel_histories": len(ids), "fit_step_ms": 1000 * float(np.median(samples)),
            "peak_bytes": torch.cuda.max_memory_allocated()}


def timed(model, batches, chunk, warmup):
    model.eval()
    ticks = []
    torch.cuda.reset_peak_memory_stats()
    begin_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for index, host in enumerate(batches):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            values = host.to("cuda")
            begin_event.record()
            parts = [model(group) for group in values.split(chunk)]
            result = parts[0] if len(parts) == 1 else torch.cat(parts)
            end_event.record()
            result.cpu()
            torch.cuda.synchronize()
            wall = (time.perf_counter_ns() - start) / 1e6
            if index >= warmup:
                ticks.append((wall, begin_event.elapsed_time(end_event)))
    return {"samples_ms": ticks, "peak_bytes": torch.cuda.max_memory_allocated()}


def configuration(name, horizon, position):
    return {"dataset": name, "horizon": horizon, "position": position, "candidates": 4, "basis": 4,
            "sampler_width": 24, "kernels": [4, 8], "sampler": "conditional"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DATA_ROOT)
    p.add_argument("--dataset", choices=FILES, required=True)
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--checkpoints", nargs="+", type=Path, help="Fit directories. Omit for initialization-only profiling.")
    p.add_argument("--windows", type=int, nargs="+", default=[1, 4])
    p.add_argument("--channel-chunk", type=int, default=256, help="Max channel histories per forward call.")
    p.add_argument("--train-batch", type=int, action="append", default=[])
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=50)
    args = p.parse_args()
    if min(*args.windows, args.channel_chunk, args.blocks, args.warmup, args.repeats, *args.train_batch) <= 0:
        p.error("All benchmark dimensions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    configs = {}
    if args.checkpoints:
        for path in args.checkpoints:
            result = json.loads((path / "result.json").read_text())
            cfg = result["config"]
            if (cfg["dataset"], cfg["horizon"]) != (args.dataset, args.horizon):
                p.error("Checkpoints must match the benchmark dataset and horizon")
            configs[path.as_posix()] = (cfg, path / "best.pt")
    else:
        configs = {position: (configuration(args.dataset, args.horizon, position), None)
                   for position in ("standard", "input", "uaa", "full")}
    spec = settings(args.dataset)
    series = Series(args.data, next(iter(configs.values()))[0], "cpu")
    first, length = series.time_range("validation")
    rng = np.random.default_rng(635)
    batches = {}
    # Reuse the exact multivariate windows in each method, block, and batch-size condition.
    draws = rng.integers(first, first + length, (args.warmup + args.repeats, max(args.windows)))
    for windows in args.windows:
        batches[windows] = [series.tensor[:, t[:, None] + series.context_offset].transpose(0, 1).reshape(
            -1, spec.context).contiguous() for t in torch.as_tensor(draws[:, :windows])]
    def load(label):
        cfg, path = configs[label]
        set_seed(2021)
        m = build_model(cfg, args.reference)
        if path:
            m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return m.cuda()

    report = {"device": torch.cuda.get_device_name(), "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "torch": str(torch.__version__), "source": series.metadata["csv_sha256"],
              "dataset": args.dataset, "horizon": args.horizon, "channels": series.channels, "chunk": args.channel_chunk,
              "warmup": args.warmup, "repeats": args.repeats, "blocks": args.blocks, "seed": 635,
              "window_origins": draws.tolist(), "measured_checkpoints": bool(args.checkpoints), "training": [], "inference": []}
    if args.train_batch:
        gpu_series = Series(args.data, next(iter(configs.values()))[0], "cuda")
        for label, (cfg, _) in configs.items():
            for batch in args.train_batch:
                torch.cuda.empty_cache()
                model = load(label)
                try:
                    measurements = profile_training(cfg, model, gpu_series, batch)
                except torch.cuda.OutOfMemoryError:
                    measurements = {"out_of_memory": True, "peak_bytes": torch.cuda.max_memory_allocated()}
                report["training"].append(dict(method=label, channel_batch=batch, **measurements))
                del model
                gc.collect()
        del gpu_series
    labels = [(name, windows) for name in configs for windows in args.windows]
    permutation = [labels[i] for i in rng.permutation(len(labels))]
    for block in range(args.blocks):
        # Random permutation followed by counterbalanced cyclic shifts and reversals.
        shift = (block * max(1, len(labels) // args.blocks)) % len(labels)
        order = permutation[shift:] + permutation[:shift]
        if block % 2:
            order = order[::-1]
        anchor = (next(iter(configs)), args.windows[0])
        order = [anchor, *order[:len(order)//2], anchor, *order[len(order)//2:], anchor]
        for index, (label, windows) in enumerate(order):
            model = load(label)
            row = {"block": block, "order": index, "method": label, "windows": windows,
                   "anchor": index in (0, len(order)//2, len(order)-1), "before": telemetry()}
            try:
                row.update(timed(model, batches[windows], args.channel_chunk, args.warmup))
            except torch.cuda.OutOfMemoryError:
                row.update(out_of_memory=True)
            row["after"] = telemetry()
            report["inference"].append(row)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        atomic_json(args.output / "partial.json", report)
        print(f"Finished timing block {block + 1}/{args.blocks}", flush=True)
    atomic_json(args.output / "profile.json", report)


if __name__ == "__main__":
    main()
