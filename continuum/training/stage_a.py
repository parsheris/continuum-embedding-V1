"""Stage A masked-language-model training on packed documents."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.amp import autocast

from continuum.config import ModelConfig, load_model_config
from continuum.data.mlm import mask_tokens
from continuum.data.stage_a import PackedDataset, make_dataloader, source_token_counts
from continuum.model import ContinuumEmbedding
from continuum.model.attention import prewarm_attention_masks

DEFAULTS = {
    "total_tokens": 16_000_000_000,
    "seq_len_schedule": [512, 1024, 2048, 4096],
    "seq_len_token_fractions": [0.50, 0.30, 0.15, 0.05],
    "mask_prob": 0.30,
    "batch_size": 32,
    "max_batch_tokens": 32768,
    "grad_accum": 4,
    "lr": 3.0e-4,
    "min_lr_ratio": 0.1,
    "weight_decay": 0.1,
    "betas": [0.9, 0.95],
    "warmup_tokens": 100_000_000,
    "max_grad_norm": 1.0,
    "log_every_steps": 50,
    "eval_every_steps": 1000,
    "save_every_steps": 2000,
    "eval_batch_size": 16,
    "eval_max_batches": 20,
    "eval_seq_len": 1024,
    "use_bf16": True,
    "use_torch_compile": True,
    "checkpoint_dir": "checkpoints/stage_a",
    "keep_last": 3,
}


class MLMForward(nn.Module):
    """Compile-friendly Stage A forward wrapper."""

    def __init__(self, model: ContinuumEmbedding):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        document_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.forward_mlm(
            input_ids, position_ids=position_ids, document_ids=document_ids
        )


def load_mlm_config(path: str | Path | None = None) -> dict:
    cfg = dict(DEFAULTS)
    if path is not None and Path(path).exists():
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        cfg.update(raw.get("mlm", {}))
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": cfg["weight_decay"]})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    betas = tuple(cfg["betas"])
    return torch.optim.AdamW(groups, lr=0.0, betas=betas, eps=1e-8)


def lr_for(
    tokens_seen: int,
    total_tokens: int,
    peak_lr: float,
    warmup_tokens: int,
    min_lr_ratio: float,
) -> float:
    if warmup_tokens > 0 and tokens_seen < warmup_tokens:
        return peak_lr * (tokens_seen / warmup_tokens)
    span = max(1, total_tokens - warmup_tokens)
    progress = min(1.0, max(0.0, (tokens_seen - warmup_tokens) / span))
    min_lr = peak_lr * min_lr_ratio
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _batch_size_for(seq_len: int, cfg: dict) -> int:
    cap = int(cfg.get("max_batch_tokens", 0) or 0)
    batch_size = int(cfg["batch_size"])
    if cap <= 0:
        return batch_size
    return max(1, min(batch_size, cap // seq_len))


def _seq_probs(cfg: dict) -> tuple[list[int], list[float]]:
    seq_lens = [int(x) for x in cfg["seq_len_schedule"]]
    fractions = [float(x) for x in cfg["seq_len_token_fractions"]]
    if len(seq_lens) != len(fractions):
        raise ValueError("seq_len_schedule and seq_len_token_fractions must match")
    weights = [f / t for f, t in zip(fractions, seq_lens) if f > 0]
    seq_lens = [t for f, t in zip(fractions, seq_lens) if f > 0]
    total = sum(weights)
    if total <= 0:
        raise ValueError("sequence-length token fractions must sum to > 0")
    return seq_lens, [w / total for w in weights]


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens_seen: int,
    consumed: dict[str, int],
    step: int,
    mask_gen: torch.Generator,
    seq_gen: torch.Generator,
    model_config: ModelConfig,
    cfg: dict,
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "tokens_seen": int(tokens_seen),
        "consumed": {str(k): int(v) for k, v in consumed.items()},
        "step": int(step),
        "mask_rng": mask_gen.get_state(),
        "seq_rng": seq_gen.get_state(),
        "torch_rng": torch.get_rng_state(),
        "model_config": model_config.to_dict(),
        "mlm_config": cfg,
    }
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    mask_gen: torch.Generator,
    seq_gen: torch.Generator,
    device: torch.device,
) -> dict:
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    mask_gen.set_state(state["mask_rng"].cpu())
    seq_gen.set_state(state["seq_rng"].cpu())
    torch.set_rng_state(state["torch_rng"].cpu())
    if device.type == "cuda" and "cuda_rng" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    return state


def _prune(out_dir: Path, keep_last: int) -> None:
    files = sorted(out_dir.glob("step_*.pt"))
    for path in files[:-keep_last] if keep_last > 0 else files:
        path.unlink(missing_ok=True)


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


@torch.inference_mode()
def evaluate(
    model: ContinuumEmbedding,
    manifest_path: str | Path,
    *,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    mask_prob: float,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    dataset = PackedDataset(manifest_path, seq_len=seq_len, loop=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=0, drop_last=False
    )
    gen = torch.Generator().manual_seed(1234)
    model.eval()
    total_loss = 0.0
    total_pred = 0
    total_tokens = 0
    batches = 0
    for batch in loader:
        masked, labels, _ = mask_tokens(
            batch["input_ids"], mask_prob, generator=gen
        )
        n_pred = int((labels != -100).sum())
        if n_pred == 0:
            continue
        batch = _to_device(batch, device)
        masked = masked.to(device)
        labels = labels.to(device)
        with autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            logits = model.forward_mlm(
                masked,
                position_ids=batch["position_ids"],
                document_ids=batch["document_ids"],
            )
            loss_sum = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
        total_loss += float(loss_sum)
        total_pred += n_pred
        total_tokens += int(batch["input_ids"].numel())
        batches += 1
        if batches >= max_batches:
            break
    model.train()
    if total_pred == 0:
        return {"loss": float("nan"), "ppl": float("nan"), "tokens": total_tokens}
    loss = total_loss / total_pred
    return {"loss": loss, "ppl": math.exp(min(loss, 50.0)), "tokens": total_tokens}


def train(
    *,
    model_config_path: str | Path = "configs/model.yaml",
    model_config: ModelConfig | None = None,
    data_config_path: str | Path | None = "configs/data.yaml",
    stage_a_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    seq_lens: list[int] | None = None,
    total_tokens: int | None = None,
    max_steps: int | None = None,
    use_compile: bool | None = None,
    precision: str | None = None,
    seed: int = 42,
    eval_every: int | None = None,
    save_every: int | None = None,
    log_every: int | None = None,
    attn_impl: str | None = None,
) -> dict:
    cfg = load_mlm_config(data_config_path)
    if batch_size is not None:
        cfg["batch_size"] = batch_size
    if grad_accum is not None:
        cfg["grad_accum"] = grad_accum
    if seq_lens is not None:
        cfg["seq_len_schedule"] = seq_lens
        cfg["seq_len_token_fractions"] = [1.0 / len(seq_lens)] * len(seq_lens)
    if total_tokens is not None:
        cfg["total_tokens"] = total_tokens
    if use_compile is not None:
        cfg["use_torch_compile"] = use_compile
    if precision is not None:
        cfg["use_bf16"] = precision == "bf16"
    if eval_every is not None:
        cfg["eval_every_steps"] = eval_every
    if save_every is not None:
        cfg["save_every_steps"] = save_every
    if log_every is not None:
        cfg["log_every_steps"] = log_every

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if cfg["use_bf16"] and device.type != "cuda":
        cfg["use_bf16"] = False

    stage_a_dir = Path(stage_a_dir or cfg.get("stage_a_dir", "data/stage_a"))
    manifest_path = stage_a_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} missing; run scripts/prepare_stage_a.py first"
        )
    holdout_manifest = stage_a_dir / "holdout" / "manifest.json"
    if not holdout_manifest.exists():
        holdout_manifest = None

    out_dir = Path(output_dir or cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    set_seed(seed)
    if model_config is None:
        model_config = load_model_config(model_config_path)
    if attn_impl is not None:
        model_config.local_attn_impl = attn_impl
    model = ContinuumEmbedding(model_config).to(device)
    optimizer = build_optimizer(model, cfg)
    mask_gen = torch.Generator().manual_seed(seed)
    seq_gen = torch.Generator().manual_seed(seed + 1)

    seq_len_opts, seq_probs = _seq_probs(cfg)
    consumed = {str(t): 0 for t in seq_len_opts}
    tokens_seen = 0
    step = 0

    resume_path = None
    if resume is not None:
        if str(resume) == "auto":
            candidate = out_dir / "latest.pt"
            resume_path = candidate if candidate.exists() else None
        else:
            resume_path = Path(resume)
            if not resume_path.exists():
                raise FileNotFoundError(resume_path)
    if resume_path is not None:
        state = _load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            mask_gen=mask_gen,
            seq_gen=seq_gen,
            device=device,
        )
        tokens_seen = int(state["tokens_seen"])
        step = int(state["step"])
        consumed = {str(k): int(v) for k, v in state["consumed"].items()}
        for t in seq_len_opts:
            consumed.setdefault(str(t), 0)
        print(f"resumed {resume_path}: step={step} tokens={tokens_seen/1e9:.3f}B")

    batch_sizes = {t: _batch_size_for(t, cfg) for t in seq_len_opts}
    loaders = {
        t: make_dataloader(
            manifest_path,
            t,
            batch_sizes[t],
            start_token=consumed[str(t)],
            loop=True,
        )
        for t in seq_len_opts
    }
    iters = {t: iter(loaders[t]) for t in seq_len_opts}

    if model_config.local_attn_impl in {"auto", "flex"} and device.type == "cuda":
        warm = list(seq_len_opts)
        if holdout_manifest is not None:
            warm.append(int(cfg["eval_seq_len"]))
        prewarm_attention_masks(warm, model_config.local_window_size, device)

    train_model: nn.Module = MLMForward(model)
    if cfg["use_torch_compile"]:
        if device.type == "cuda":
            train_model = torch.compile(train_model, dynamic=False)
        else:
            print("warning: torch.compile requested but device is CPU; running eagerly")

    params = model.num_parameters()
    print(
        f"Stage A: params={params/1e6:.2f}M device={device} "
        f"batch={batch_sizes} accum={cfg['grad_accum']} "
        f"tokens={cfg['total_tokens']/1e9:.2f}B seq_lens={seq_len_opts}"
    )
    try:
        counts = source_token_counts(manifest_path)
        total = sum(counts.values())
        if total:
            mix = ", ".join(f"{k}={v/total:.1%}" for k, v in counts.items())
            print(f"data: {total/1e9:.3f}B tokens ({mix})")
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"warning: could not summarize data mixture: {exc}")
    print(f"output={out_dir} resume={resume_path}")

    use_bf16 = bool(cfg["use_bf16"])
    grad_accum = int(cfg["grad_accum"])
    t_start = time.time()
    last_log_time = t_start
    last_log_tokens = tokens_seen
    last_loss = float("nan")
    last_lr = 0.0
    summary: dict = {}

    try:
        while tokens_seen < int(cfg["total_tokens"]):
            if max_steps is not None and step >= max_steps:
                break
            lr = lr_for(
                tokens_seen,
                int(cfg["total_tokens"]),
                float(cfg["lr"]),
                int(cfg["warmup_tokens"]),
                float(cfg["min_lr_ratio"]),
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            pred_count = 0
            step_tokens = 0

            for _ in range(grad_accum):
                idx = int(
                    torch.multinomial(
                        torch.tensor(seq_probs), 1, generator=seq_gen
                    ).item()
                )
                seq_len = seq_len_opts[idx]
                batch = next(iters[seq_len])
                n_tokens = int(batch["input_ids"].numel())
                tokens_seen += n_tokens
                step_tokens += n_tokens
                consumed[str(seq_len)] += n_tokens

                masked, labels, _ = mask_tokens(
                    batch["input_ids"], float(cfg["mask_prob"]), generator=mask_gen
                )
                n_pred = int((labels != -100).sum())
                if n_pred == 0:
                    continue
                batch = _to_device(batch, device)
                masked = masked.to(device)
                labels = labels.to(device)
                with autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    logits = train_model(
                        masked, batch["position_ids"], batch["document_ids"]
                    )
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                        ignore_index=-100,
                    )
                loss_sum += float(loss.detach()) * n_pred
                pred_count += n_pred
                (loss / grad_accum).backward()

            if pred_count == 0:
                continue
            if cfg["max_grad_norm"] > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["max_grad_norm"])
                )
            optimizer.step()
            step += 1
            last_loss = loss_sum / pred_count
            last_lr = lr

            if step % int(cfg["log_every_steps"]) == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.time()
                dt = max(now - last_log_time, 1e-9)
                interval_tokens = tokens_seen - last_log_tokens
                tok_s = interval_tokens / dt
                peak = (
                    torch.cuda.max_memory_allocated() / 1e9
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "type": "train",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "loss": last_loss,
                    "lr": last_lr,
                    "tokens_per_second": tok_s,
                    "peak_memory_gb": peak,
                    "elapsed_sec": now - t_start,
                }
                _append_jsonl(metrics_path, row)
                print(
                    f"step {step:6d} | {tokens_seen/1e9:7.3f}B tok | "
                    f"loss {last_loss:7.4f} | lr {last_lr:.2e} | "
                    f"{tok_s/1e3:6.1f}k tok/s | {peak:5.1f}GB"
                )
                last_log_time = now
                last_log_tokens = tokens_seen

            if (
                holdout_manifest is not None
                and int(cfg["eval_every_steps"]) > 0
                and step % int(cfg["eval_every_steps"]) == 0
            ):
                ev = evaluate(
                    model,
                    holdout_manifest,
                    seq_len=int(cfg["eval_seq_len"]),
                    batch_size=int(cfg["eval_batch_size"]),
                    max_batches=int(cfg["eval_max_batches"]),
                    mask_prob=float(cfg["mask_prob"]),
                    device=device,
                    use_bf16=use_bf16,
                )
                ev.update({"type": "eval", "step": step, "tokens_seen": tokens_seen})
                _append_jsonl(metrics_path, ev)
                print(
                    f"  eval step {step}: loss {ev['loss']:.4f} "
                    f"ppl {ev['ppl']:.2f} ({ev['tokens']/1e6:.2f}M tok)"
                )

            if int(cfg["save_every_steps"]) > 0 and step % int(cfg["save_every_steps"]) == 0:
                path = out_dir / f"step_{step:07d}.pt"
                _save_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    tokens_seen=tokens_seen,
                    consumed=consumed,
                    step=step,
                    mask_gen=mask_gen,
                    seq_gen=seq_gen,
                    model_config=model_config,
                    cfg=cfg,
                )
                _save_checkpoint(
                    out_dir / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    tokens_seen=tokens_seen,
                    consumed=consumed,
                    step=step,
                    mask_gen=mask_gen,
                    seq_gen=seq_gen,
                    model_config=model_config,
                    cfg=cfg,
                )
                _prune(out_dir, int(cfg["keep_last"]))
                print(f"  saved {path}")

        summary = {
            "step": step,
            "tokens_seen": tokens_seen,
            "consumed": consumed,
            "loss": last_loss,
            "elapsed_sec": time.time() - t_start,
        }
    finally:
        _save_checkpoint(
            out_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            tokens_seen=tokens_seen,
            consumed=consumed,
            step=step,
            mask_gen=mask_gen,
            seq_gen=seq_gen,
            model_config=model_config,
            cfg=cfg,
        )
        _save_checkpoint(
            out_dir / "final.pt",
            model=model,
            optimizer=optimizer,
            tokens_seen=tokens_seen,
            consumed=consumed,
            step=step,
            mask_gen=mask_gen,
            seq_gen=seq_gen,
            model_config=model_config,
            cfg=cfg,
        )
        _append_jsonl(metrics_path, {"type": "end", **summary})
        print(
            f"done: step={step} tokens={tokens_seen/1e9:.3f}B "
            f"loss={last_loss:.4f} -> {out_dir/'final.pt'}"
        )

    return summary
