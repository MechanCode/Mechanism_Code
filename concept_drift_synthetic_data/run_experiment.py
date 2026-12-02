"""Final experiment: generate data, select lambda, train two models, measure covariance."""
import argparse
from dataclasses import asdict
from datetime import datetime
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import venv
import warnings

ROOT = Path(__file__).resolve().parent


def ensure_dependencies():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or newer is required")
    if all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "torch")):
        return
    environment = ROOT / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.executable).resolve() != python.resolve():
        if not python.is_file():
            print("Creating .venv for the experiment...", flush=True)
            venv.EnvBuilder(with_pip=True).create(environment)
        raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))
    print("Installing experiment dependencies (internet required)...", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT/"requirements.txt")], check=True)
    importlib.invalidate_caches()


if __name__ == "__main__":
    ensure_dependencies()
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from data import SEED, LEVELS, LENGTHS, SEQ_LEN, PRED_LEN, STRIDE, dataset, generate_data
from models import DLinear, PatchTST
from poisson_lambda import LambdaConfig, select_lambda

K, TRIALS, PROJECTION_DIM = 60, 10000, 128
PROJECTION_SEEDS = range(2026, 2056)
EPOCHS, TRAIN_BATCH, LEARNING_RATE = 30, 64, 0.001


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(model_type, arrays, device, checkpoint):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    generator = torch.Generator().manual_seed(SEED)
    loaders = {split: DataLoader(dataset(arrays, "reference", split), batch_size=TRAIN_BATCH,
                shuffle=split == "train", generator=generator if split == "train" else None)
               for split in ("train", "val")}
    model = model_type().float().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                loss = nn.functional.mse_loss(model(x.to(device)), y.to(device))
                total += float(loss) * len(x)
                count += len(x)
        validation = total / count
        if validation < best:
            best = validation
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, checkpoint)
        print(f"{model_type.__name__}: epoch {epoch}/{EPOCHS}, val_mse={validation:.8f}", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


def sampling_matrices(count, lam):
    """Two independent streams; each selected gradient always has weight 1/K."""
    streams = np.random.SeedSequence([SEED, 1]).spawn(2)
    rng = np.random.default_rng(streams[0])
    chunks = []
    for start in range(0, TRIALS, 500):
        selected = rng.random((min(500, TRIALS-start), count)) < K/count
        chunks.append(sparse.csr_matrix(selected, dtype=np.float64))
    ordinary = sparse.vstack(chunks, format="csr") / K
    windows = np.array_split(np.arange(count, dtype=np.int64), math.floor(K/lam))
    rng = np.random.default_rng(streams[1])
    row_parts, col_parts = [], []
    for members in windows:
        rows = np.flatnonzero(rng.random(TRIALS) < K/len(windows))
        columns = rng.integers(members[0], members[-1]+1, size=len(rows))
        row_parts.append(rows)
        col_parts.append(columns)
    rows, columns = np.concatenate(row_parts), np.concatenate(col_parts)
    spaced = sparse.csr_matrix((np.full(len(rows), 1/K), (rows, columns)), shape=(TRIALS, count))
    return {"poisson": ordinary, "poisson_spaced": spaced}, windows


def collect_gradients(model, samples, device):
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradients = []
    for index, (x, y) in enumerate(samples):
        loss = nn.functional.mse_loss(model(x.to(device).unsqueeze(0)), y.to(device).unsqueeze(0))
        values = torch.autograd.grad(loss, parameters)
        gradients.append(torch.cat([g.detach().reshape(-1) for g in values]).cpu().numpy())
        if (index+1) % 500 == 0 or index+1 == len(samples):
            print(f"  gradients {index+1}/{len(samples)}", flush=True)
    return np.stack(gradients)


def project(gradients_transpose, named_parameters, seed):
    """Original parameter-name-based CountSketch, with the same random mapping."""
    buckets, signs = [], []
    for name, parameter in named_parameters:
        digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
        parameter_seed = int.from_bytes(digest[:8], "little") % (2**63-1)
        generator = torch.Generator().manual_seed(parameter_seed)
        buckets.append(torch.randint(PROJECTION_DIM, (parameter.numel(),), generator=generator, dtype=torch.int64).numpy())
        sign = torch.randint(0, 2, (parameter.numel(),), generator=generator, dtype=torch.int8)
        signs.append(sign.mul(2).sub(1).float().numpy())
    buckets, signs = np.concatenate(buckets), np.concatenate(signs)
    sketch = sparse.csr_matrix((signs, (buckets, np.arange(len(buckets)))), shape=(PROJECTION_DIM, len(buckets)))
    return np.asarray(sketch @ gradients_transpose).T.astype(np.float64)


def measure(model, samples, device, draws, windows):
    gradients = collect_gradients(model, samples, device)
    squared = np.einsum("ij,ij->i", gradients, gradients, dtype=np.float64)
    q, xi = K/len(gradients), K/len(windows)
    spaced_trace = 0.0
    for members in windows:
        mean = gradients[members].mean(axis=0, dtype=np.float64)
        spaced_trace += xi*float(squared[members].mean()) - xi*xi*float(mean @ mean)
    metrics = {
        "poisson": {"trace": q*(1-q)*float(squared.sum())/K**2},
        "poisson_spaced": {"trace": max(spaced_trace/K**2, 0.0)},
    }
    source = np.ascontiguousarray(gradients.T)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    projections = []
    for index, seed in enumerate(PROJECTION_SEEDS):
        projected = project(source, parameters, seed)
        for method, weights in draws.items():
            estimates = np.asarray(weights @ projected)
            centered = estimates - estimates.mean(axis=0)
            covariance = centered.T @ centered / TRIALS
            eigenvalues = np.linalg.eigvalsh((covariance + covariance.T)/2)
            projections.append({"projection_seed": seed, "method": method,
                                "frobenius": float(np.sqrt(np.square(eigenvalues).sum())),
                                "spectral": float(eigenvalues[-1])})
        if (index+1) % 5 == 0:
            print(f"  projections {index+1}/{len(PROJECTION_SEEDS)}", flush=True)
    for method in draws:
        for metric in ("frobenius", "spectral"):
            metrics[method][metric] = float(np.mean([row[metric] for row in projections if row["method"] == method]))
    return metrics, projections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a visible CUDA device such as cuda:0")
    parser.add_argument("--output-dir", type=Path, help="New empty output directory; defaults to results/<timestamp>")
    args = parser.parse_args()
    output = (args.output_dir or ROOT/"results"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new empty output directory: {output}")
    device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device")
    torch.set_num_threads(2)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check your PyTorch build and GPU driver")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    selector = LambdaConfig(LENGTHS["train"], SEQ_LEN+PRED_LEN, STRIDE, K)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lam = select_lambda(selector)
    config = dict(seed=SEED, levels=LEVELS, split_lengths=LENGTHS,
                  seq_len=SEQ_LEN, pred_len=PRED_LEN, stride=STRIDE, channels=5,
                  epochs=EPOCHS, train_batch_size=TRAIN_BATCH, learning_rate=LEARNING_RATE,
                  sampling_seed=SEED, sampling_stream_id=1, trials=TRIALS,
                  projection_dimension=PROJECTION_DIM, projection_seeds=list(PROJECTION_SEEDS),
                  lambda_inputs=asdict(selector), selected_lambda=lam, window_count=math.floor(K/lam),
                  window_probability=K/math.floor(K/lam), lambda_selection="computed",
                  torch=torch.__version__, numpy=np.__version__, device=str(device), status="running")
    def save_config():
        (output/"config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    save_config()
    print(f"Output: {output}\nDevice: {device}\nComputed lambda: {lam:.16f}", flush=True)
    summaries, absolute, projections = [], [], []
    try:
        arrays = generate_data()
        np.savez_compressed(output/"data.npz", **arrays)
        draws, windows = sampling_matrices(len(dataset(arrays, "reference", "train")), lam)
        for model_type in (DLinear, PatchTST):
            name = model_type.__name__
            model = train(model_type, arrays, device, output/f"{name}.pth")
            for level, amplitude in LEVELS.items():
                print(f"MEASURE {name}/{level}", flush=True)
                metrics, projected = measure(model, dataset(arrays, level, "train"), device, draws, windows)
                row = dict(model=name, level=level, a=amplitude, D=2*amplitude, seed=SEED)
                for metric in ("trace", "frobenius", "spectral"):
                    p, s = metrics["poisson"][metric], metrics["poisson_spaced"][metric]
                    reduction = 100*(1-s/p)
                    row[f"{metric}_reduction_percent"] = reduction
                    absolute.append(dict(model=name, level=level, D=2*amplitude, metric=metric,
                                         poisson=p, poisson_spaced=s, reduction_percent=reduction))
                summaries.append(row)
                projections.extend({"model": name, "level": level, **p} for p in projected)
                write_csv(output/"single_seed_results.csv", summaries)
                write_csv(output/"absolute_metrics.csv", absolute)
                write_csv(output/"projection_metrics.csv", projections)
                print("  reduction (%): " + ", ".join(f"{m}={row[m+'_reduction_percent']:.2f}" for m in ("trace", "frobenius", "spectral")), flush=True)
        config["status"] = "completed"
    except BaseException as error:
        config.update(status="failed", error=repr(error))
        raise
    finally:
        save_config()
    print(f"COMPLETED: {output/'single_seed_results.csv'}", flush=True)


if __name__ == "__main__":
    main()
