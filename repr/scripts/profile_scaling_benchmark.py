#!/usr/bin/env python3
"""Scaling Benchmark: 1-GPU vs Multi-GPU/Multi-Node + Real HDF5 + Checkpoints.

Supports:
  1. Synthetic GPU tensor compute/VRAM saturation benchmarks (Phases A, B, C)
  2. Real HDF5 DataLoader (`horizon_master.vds.h5`) with I/O vs. compute overlap profiling
  3. Pretrained checkpoint integration (`VoComni-H`, `BrainSegFounder`, `SuPreM`, Stage 1/2/4)
  4. Single-node (1–4 GPUs) and Multi-node (2–4 nodes / 8–16 GPUs across Slingshot-11) FSDP/DDP
"""

import os
import sys
import gc
import time
import json
import socket
import argparse
import logging
from pathlib import Path
from contextlib import contextmanager
from typing import Dict, Any, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("scaling_benchmark")

GH200_VRAM_GB = 95.0  # usable CUDA VRAM on JUPITER GH200


def setup_distributed() -> Tuple[int, int, int]:
    """Initialize NCCL distributed process group when launched under torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        logger.info(
            f"Distributed init: rank={rank}/{world_size}, local_rank={local_rank}, "
            f"host={socket.gethostname()}, device=cuda:{local_rank}"
        )
        return rank, world_size, local_rank
    logger.info(f"Single-GPU mode on host={socket.gethostname()}")
    return 0, 1, 0


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_rank() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def gpu_cleanup() -> None:
    try:
        from torch import _dynamo
        _dynamo.reset()
    except Exception:
        pass
    gc.collect()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    remaining = torch.cuda.memory_allocated() / (1024**3)
    if is_main_rank():
        logger.info(f"GPU cleanup done: {remaining:.3f} GB still allocated")


@contextmanager
def phase_timer(name: str):
    if is_main_rank():
        logger.info("═" * 60)
        logger.info(f"Starting {name}")
        logger.info("═" * 60)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    yield
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if is_main_rank():
        logger.info(f"{name} completed in {elapsed:.2f}s")


def get_memory_stats() -> Dict[str, float]:
    return {
        "allocated_gb": torch.cuda.memory_allocated() / (1024**3),
        "reserved_gb": torch.cuda.memory_reserved() / (1024**3),
        "peak_allocated_gb": torch.cuda.max_memory_allocated() / (1024**3),
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / (1024**3),
    }


def _next_hdf5_batch(loader, state: Dict[str, Any], sampler) -> Dict[str, Any]:
    """Pull next batch from persistent DataLoader iterator, reshuffling on epoch wrap."""
    if state["iter"] is None:
        if sampler is not None:
            sampler.set_epoch(state["epoch"])
        state["iter"] = iter(loader)
    try:
        return next(state["iter"])
    except StopIteration:
        state["epoch"] += 1
        if sampler is not None:
            sampler.set_epoch(state["epoch"])
        state["iter"] = iter(loader)
        return next(state["iter"])


def _compute_grad_norm(model: nn.Module) -> float:
    base = getattr(model, "_orig_mod", model)
    if hasattr(base, "clip_grad_norm_"):
        return float(base.clip_grad_norm_(1e9))
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))


def _finalize_io_profile(
    elapsed_s: float,
    exposed_io_s: float,
    h2d_events: List[Tuple[torch.cuda.Event, torch.cuda.Event]],
    compute_events: List[Tuple[torch.cuda.Event, torch.cuda.Event]],
    n_steps: int,
    num_workers: int,
    dataset_len: int,
) -> Dict[str, Any]:
    h2d_ms = sum(s.elapsed_time(e) for s, e in h2d_events)
    comp_ms = sum(s.elapsed_time(e) for s, e in compute_events)
    io_stall_pct = (exposed_io_s / elapsed_s * 100.0) if elapsed_s > 0 else 0.0
    return {
        "data_mode": "hdf5",
        "dataset_visits": dataset_len,
        "num_workers": num_workers,
        "exposed_io_s": round(exposed_io_s, 3),
        "io_wait_ms_avg": round(exposed_io_s / max(n_steps, 1) * 1000.0, 2),
        "h2d_ms_avg": round(h2d_ms / max(n_steps, 1), 2),
        "compute_ms_avg": round(comp_ms / max(n_steps, 1), 2),
        "io_stall_pct": round(io_stall_pct, 1),
        "overlap_efficiency_pct": round(max(0.0, 100.0 - io_stall_pct), 1),
        "compute_busy_pct": round((comp_ms / 1000.0) / max(elapsed_s, 1e-6) * 100.0, 1),
    }


def benchmark_phase_a(
    batch_size: int = 8,
    vol_shape: Tuple[int, ...] = (4, 128, 128, 64),
    feature_size: int = 48,
    n_steps: int = 10,
    use_fsdp: bool = False,
    use_compile: bool = False,
    pretrained_a: Optional[str] = None,
    data_mode: str = "synthetic",
    vds_path: str = "data/hdf5/horizon_master.vds.h5",
    hdf5_cohorts: Tuple[str, ...] = ("lumiere",),
    num_workers: int = 4,
    prefetch_factor: int = 2,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Benchmark Phase A with SwinUNETR / VoComni-H (synthetic or real HDF5)."""
    from src.pipeline.stage1_supervisors.models import SwinUNETREncoder

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0

    if is_main_rank():
        logger.info(
            f"Phase A: SwinUNETR feature_size={feature_size}, batch={batch_size}, "
            f"vol_shape={vol_shape}, data_mode={data_mode}, pretrained={pretrained_a}"
        )

    torch.cuda.reset_peak_memory_stats()

    encoder = SwinUNETREncoder(
        in_channels=vol_shape[0],
        feature_dim=768,
        feature_size=feature_size,
        depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24),
        use_v2=False,
        pretrained=pretrained_a,
    ).to(device).to(torch.bfloat16)

    ckpt_info = getattr(encoder, "pretrained_load_info", None)
    n_params = sum(p.numel() for p in encoder.parameters())
    if is_main_rank():
        logger.info(f"  Encoder params: {n_params / 1e6:.1f}M")

    if dist.is_initialized():
        if use_fsdp and n_params > 400_000_000:
            import functools
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                ShardingStrategy,
                MixedPrecision,
            )
            from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
            from monai.networks.nets.swin_unetr import SwinTransformerBlock

            mp_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.bfloat16,
            )
            wrap_policy = functools.partial(
                transformer_auto_wrap_policy,
                transformer_layer_cls={SwinTransformerBlock},
            )
            encoder = FSDP(
                encoder,
                auto_wrap_policy=wrap_policy,
                mixed_precision=mp_policy,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                device_id=torch.cuda.current_device(),
                use_orig_params=True,
                limit_all_gathers=True,
                forward_prefetch=True,
            )
            if is_main_rank():
                logger.info("  FSDP applied to Phase A encoder (FULL_SHARD)")
        else:
            from torch.nn.parallel import DistributedDataParallel as DDP

            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            encoder = DDP(
                encoder,
                device_ids=[local_rank],
                static_graph=True,
                gradient_as_bucket_view=True,
                bucket_cap_mb=50,
            )

    if use_compile:
        try:
            encoder = torch.compile(encoder, mode="default", dynamic=False)
            if is_main_rank():
                logger.info("  torch.compile (mode=default) applied to encoder")
        except Exception as e:
            if is_main_rank():
                logger.warning(f"  torch.compile failed: {e}")

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-4)
    encoder.train()

    loader = sampler = dataset = None
    iter_state = {"iter": None, "epoch": 0}
    if data_mode == "hdf5":
        from src.pipeline.data.visit_dataset import build_real_hdf5_loader

        loader, sampler, dataset = build_real_hdf5_loader(
            vds_path=vds_path,
            batch_size=batch_size,
            target_shape=tuple(vol_shape[1:]),
            cohorts=hdf5_cohorts,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            world_size=world_size,
            rank=rank,
        )
        if is_main_rank():
            logger.info(
                f"  Real HDF5 DataLoader: {len(dataset)} visits from {vds_path}, "
                f"cohorts={hdf5_cohorts}, workers={num_workers}"
            )

    # Warmup
    for _ in range(2):
        if data_mode == "hdf5":
            batch = _next_hdf5_batch(loader, iter_state, sampler)
            x = batch["image"].to(device, non_blocking=True)
        else:
            x = torch.randn(batch_size, *vol_shape, device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = encoder(x)
            loss = (emb - 0.1).pow(2).mean()
        loss.backward()
        optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    exposed_io_s = 0.0
    h2d_events, comp_events = [], []
    losses: List[float] = []
    grad_norm_0 = None
    total_items = 0

    start = time.perf_counter()
    for step in range(n_steps):
        if data_mode == "hdf5":
            t0 = time.perf_counter()
            batch = _next_hdf5_batch(loader, iter_state, sampler)
            exposed_io_s += time.perf_counter() - t0

        ev_h2d = torch.cuda.Event(enable_timing=True)
        ev_comp0 = torch.cuda.Event(enable_timing=True)
        ev_comp1 = torch.cuda.Event(enable_timing=True)

        ev_h2d.record()
        if data_mode == "hdf5":
            x = batch["image"].to(device, non_blocking=True)
        else:
            x = torch.randn(batch_size, *vol_shape, device=device, dtype=torch.bfloat16)

        ev_comp0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = encoder(x)
            loss = (emb - 0.1).pow(2).mean()
        loss.backward()
        if step == 0:
            grad_norm_0 = _compute_grad_norm(encoder)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ev_comp1.record()

        h2d_events.append((ev_h2d, ev_comp0))
        comp_events.append((ev_comp0, ev_comp1))
        losses.append(float(loss.detach().item()))
        total_items += x.size(0)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    mem = get_memory_stats()

    result: Dict[str, Any] = {
        "phase": "A",
        "model": f"SwinUNETR-{feature_size}",
        "params_M": round(n_params / 1e6, 1),
        "batch_size": batch_size,
        "ngpus": world_size,
        "use_fsdp": use_fsdp and dist.is_initialized() and n_params > 400_000_000,
        "use_compile": use_compile,
        "n_steps": n_steps,
        "elapsed_s": round(elapsed, 3),
        "throughput_vol_s": round((total_items * world_size) / elapsed, 2),
        "peak_vram_gb": round(mem["peak_allocated_gb"], 2),
        "occupancy_pct": round(mem["peak_allocated_gb"] / GH200_VRAM_GB * 100, 1),
        "vol_shape": list(vol_shape),
        "initial_loss": round(losses[0], 6) if losses else None,
        "final_loss": round(losses[-1], 6) if losses else None,
        "grad_norm_step0": round(grad_norm_0, 4) if grad_norm_0 is not None else None,
    }
    if ckpt_info is not None:
        result["checkpoint"] = ckpt_info
    if data_mode == "hdf5" and dataset is not None:
        result["io_profile"] = _finalize_io_profile(
            elapsed, exposed_io_s, h2d_events, comp_events, n_steps, num_workers, len(dataset)
        )
        dataset.close()

    if is_main_rank():
        logger.info(f"  Phase A Results: {json.dumps(result, indent=2)}")

    del encoder, optimizer
    gpu_cleanup()
    return result


def benchmark_phase_b(
    batch_size: int = 32,
    grad_accum: int = 2,
    n_steps: int = 10,
    use_fsdp: bool = True,
    use_compile: bool = True,
    vae_channels: Tuple[int, ...] = (256, 512, 1024),
    latent_input_shape: Tuple[int, ...] = (16, 32, 32, 16),
    l2_channels: int = 512,
    pretrained_b: Optional[str] = None,
    data_mode: str = "synthetic",
    vds_path: str = "data/hdf5/horizon_master.vds.h5",
    hdf5_cohorts: Tuple[str, ...] = ("lumiere",),
    vol_shape_b: Tuple[int, int, int] = (256, 256, 128),
    num_workers: int = 4,
    prefetch_factor: int = 2,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Benchmark Phase B: 756M CausalVAE with FSDP, checkpoints, and optional real HDF5."""
    from src.pipeline.stage2_causal_vae.architecture import TwoScaleHierarchicalCausalVAE

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0

    if is_main_rank():
        logger.info(
            f"Phase B: VAE channels={vae_channels}, batch={batch_size}, grad_accum={grad_accum}, "
            f"fsdp={use_fsdp}, compile={use_compile}, data_mode={data_mode}, pretrained={pretrained_b}, gpus={world_size}"
        )

    torch.cuda.reset_peak_memory_stats()

    vae = TwoScaleHierarchicalCausalVAE(
        in_channels=4,
        anatomy_channels=4,
        disease_channels=8,
        global_disease_dim=128,
        patient_dim=64,
        style_dim=64,
        vae_channels=vae_channels,
        vae_num_res_blocks=3,
        l2_channels=l2_channels,
        backbone="monai",
    ).to(device).to(torch.bfloat16)

    ckpt_info = None
    if pretrained_b:
        from src.pipeline.checkpoint_utils import load_matching_weights
        ckpt_info = load_matching_weights(vae, pretrained_b)

    n_params = sum(p.numel() for p in vae.parameters())
    if is_main_rank():
        logger.info(f"  VAE params: {n_params / 1e6:.1f}M")

    if use_fsdp and dist.is_initialized():
        import functools
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            ShardingStrategy,
            MixedPrecision,
        )
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        )
        wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=10_000_000)
        vae = FSDP(
            vae,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp_policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=torch.cuda.current_device(),
            use_orig_params=True,
            limit_all_gathers=True,
            forward_prefetch=True,
        )
        if is_main_rank():
            logger.info("  FSDP applied (FULL_SHARD)")
    elif dist.is_initialized():
        from torch.nn.parallel import DistributedDataParallel as DDP

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        vae = DDP(
            vae,
            device_ids=[local_rank],
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            bucket_cap_mb=50,
        )

    if use_compile:
        try:
            from torch import _dynamo
            _dynamo.config.suppress_errors = True
            vae = torch.compile(vae, mode="default", dynamic=False, fullgraph=False)
            if is_main_rank():
                logger.info("  torch.compile (mode=default) applied to VAE")
        except Exception as e:
            if is_main_rank():
                logger.warning(f"  torch.compile failed: {e}")

    optimizer = torch.optim.AdamW(vae.parameters(), lr=1e-4)
    vae.train()

    loader = sampler = dataset = None
    iter_state = {"iter": None, "epoch": 0}
    use_cached = (data_mode != "hdf5")
    if data_mode == "hdf5":
        from src.pipeline.data.visit_dataset import build_real_hdf5_loader

        loader, sampler, dataset = build_real_hdf5_loader(
            vds_path=vds_path,
            batch_size=batch_size,
            target_shape=vol_shape_b,
            cohorts=hdf5_cohorts,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            world_size=world_size,
            rank=rank,
        )

    input_shape = (batch_size, *latent_input_shape)
    for _ in range(2):
        if data_mode == "hdf5":
            batch = _next_hdf5_batch(loader, iter_state, sampler)
            x = batch["image"].to(device, non_blocking=True)
        else:
            x = torch.randn(*input_shape, device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            enc = vae(x, cached=use_cached)
            recon = enc["recon"]
            target = x if data_mode == "hdf5" else torch.zeros_like(recon)
            recon_loss = F.mse_loss(recon, target)
            kl_loss = -0.5 * torch.mean(1 + enc["logvar_d"] - enc["mu_d"] ** 2 - enc["logvar_d"].exp())
            loss = (recon_loss + 0.01 * kl_loss) / grad_accum
        loss.backward()
        optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    exposed_io_s = 0.0
    h2d_events, comp_events = [], []
    losses: List[float] = []
    grad_norm_0 = None
    total_items = 0

    optimizer.zero_grad(set_to_none=True)
    start = time.perf_counter()

    for step in range(n_steps):
        if data_mode == "hdf5":
            t0 = time.perf_counter()
            batch = _next_hdf5_batch(loader, iter_state, sampler)
            exposed_io_s += time.perf_counter() - t0

        ev_h2d = torch.cuda.Event(enable_timing=True)
        ev_comp0 = torch.cuda.Event(enable_timing=True)
        ev_comp1 = torch.cuda.Event(enable_timing=True)

        ev_h2d.record()
        if data_mode == "hdf5":
            x = batch["image"].to(device, non_blocking=True)
        else:
            x = torch.randn(*input_shape, device=device, dtype=torch.bfloat16)

        ev_comp0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            enc = vae(x, cached=use_cached)
            recon = enc["recon"]
            target = x if data_mode == "hdf5" else torch.zeros_like(recon)
            recon_loss = F.mse_loss(recon, target)
            kl_loss = -0.5 * torch.mean(1 + enc["logvar_d"] - enc["mu_d"] ** 2 - enc["logvar_d"].exp())
            loss = (recon_loss + 0.01 * kl_loss) / grad_accum

        loss.backward()
        if step == 0:
            grad_norm_0 = _compute_grad_norm(vae)
        if (step + 1) % grad_accum == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        ev_comp1.record()

        h2d_events.append((ev_h2d, ev_comp0))
        comp_events.append((ev_comp0, ev_comp1))
        losses.append(float(loss.detach().item() * grad_accum))
        total_items += x.size(0)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    mem = get_memory_stats()

    result: Dict[str, Any] = {
        "phase": "B",
        "model": f"CausalVAE-{'-'.join(map(str, vae_channels))}",
        "params_M": round(n_params / 1e6, 1),
        "batch_size": batch_size,
        "effective_batch": batch_size * grad_accum,
        "grad_accum": grad_accum,
        "ngpus": world_size,
        "use_fsdp": use_fsdp and dist.is_initialized(),
        "use_compile": use_compile,
        "n_steps": n_steps,
        "elapsed_s": round(elapsed, 3),
        "throughput_vol_s": round((total_items * world_size) / elapsed, 2),
        "peak_vram_gb": round(mem["peak_allocated_gb"], 2),
        "occupancy_pct": round(mem["peak_allocated_gb"] / GH200_VRAM_GB * 100, 1),
        "initial_loss": round(losses[0], 6) if losses else None,
        "final_loss": round(losses[-1], 6) if losses else None,
        "grad_norm_step0": round(grad_norm_0, 4) if grad_norm_0 is not None else None,
    }
    if ckpt_info is not None:
        result["checkpoint"] = ckpt_info
    if data_mode == "hdf5" and dataset is not None:
        result["io_profile"] = _finalize_io_profile(
            elapsed, exposed_io_s, h2d_events, comp_events, n_steps, num_workers, len(dataset)
        )
        dataset.close()

    if is_main_rank():
        logger.info(f"  Phase B Results: {json.dumps(result, indent=2)}")

    del vae, optimizer
    gpu_cleanup()
    return result


def benchmark_phase_c(
    batch_size: int = 24,
    n_steps: int = 10,
    use_spectral: bool = True,
    domain: str = "gbm",
    pde_shape: Optional[Tuple[int, int, int]] = None,
    dx_mm: float = 8.0,
    pretrained_c: Optional[str] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Benchmark Phase C: ODE solver with spectral Laplacian & optional Stage-4 checkpoint."""
    from src.pipeline.stage4_dynamics.solver import ContinuousDiscreteJumpSolver

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if is_main_rank():
        logger.info(
            f"Phase C: domain={domain}, batch={batch_size}, spectral={use_spectral}, "
            f"pretrained={pretrained_c}, gpus={world_size}"
        )

    torch.cuda.reset_peak_memory_stats()

    solver = ContinuousDiscreteJumpSolver(domain=domain, dt_cfl_days=7.0)
    latent_shape = pde_shape or ((24, 28, 20) if domain == "gbm" else (32, 32, 16))

    if domain == "gbm":
        from src.pipeline.stage4_dynamics.gbm_biophysical import GlioblastomaBiophysicalPDE
        solver.spatial_pde = GlioblastomaBiophysicalPDE(
            latent_shape=latent_shape, dx_mm=dx_mm, use_spectral=use_spectral
        )
    else:
        from src.pipeline.stage4_dynamics.breast_fast_slow import BreastFastSlowBiophysicalPDE
        solver.spatial_pde = BreastFastSlowBiophysicalPDE(
            latent_shape=latent_shape, dx_mm=dx_mm, use_spectral=use_spectral
        )

    ckpt_info = None
    if pretrained_c:
        from src.pipeline.checkpoint_utils import load_matching_weights
        ckpt_info = load_matching_weights(solver, pretrained_c)

    solver = solver.to(device).to(torch.bfloat16)
    n_params = sum(p.numel() for p in solver.parameters())

    if dist.is_initialized():
        solver.wrap_for_cluster()

    optimizer = torch.optim.AdamW(solver.parameters(), lr=1e-4)
    solver.train()
    D, H, W = latent_shape

    for _ in range(2):
        u_d = torch.randn(batch_size, 8, D, H, W, device=device, dtype=torch.bfloat16)
        v_sys = torch.randn(batch_size, 160, device=device, dtype=torch.bfloat16)
        phi = torch.ones(batch_size, 1, D, H, W, device=device, dtype=torch.bfloat16)
        c_drug = torch.zeros(batch_size, 16, device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_out, v_out = solver.integrate_interval(u_d, v_sys, 0.0, 14.0, phi, c_drug, 0.0)
            loss = u_out.mean() + v_out.mean()
        loss.backward()
        optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    total_traj = 0
    for _ in range(n_steps):
        u_d = torch.randn(batch_size, 8, D, H, W, device=device, dtype=torch.bfloat16)
        v_sys = torch.randn(batch_size, 160, device=device, dtype=torch.bfloat16)
        phi = torch.ones(batch_size, 1, D, H, W, device=device, dtype=torch.bfloat16)
        c_drug = torch.zeros(batch_size, 16, device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            u_out, v_out = solver.integrate_interval(u_d, v_sys, 0.0, 14.0, phi, c_drug, 0.0)
            loss = u_out.mean() + v_out.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total_traj += batch_size

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    mem = get_memory_stats()

    result: Dict[str, Any] = {
        "phase": "C",
        "model": f"{'Spectral' if use_spectral else 'FD'}-{domain.upper()}-Solver",
        "params_M": round(n_params / 1e6, 1),
        "batch_size": batch_size,
        "ngpus": world_size,
        "use_spectral": use_spectral,
        "n_steps": n_steps,
        "elapsed_s": round(elapsed, 3),
        "throughput_traj_s": round((total_traj * world_size) / elapsed, 2),
        "peak_vram_gb": round(mem["peak_allocated_gb"], 2),
        "occupancy_pct": round(mem["peak_allocated_gb"] / GH200_VRAM_GB * 100, 1),
        "latent_shape": list(latent_shape),
    }
    if ckpt_info is not None:
        result["checkpoint"] = ckpt_info

    if is_main_rank():
        logger.info(f"  Phase C Results: {json.dumps(result, indent=2)}")

    del solver, optimizer
    gpu_cleanup()
    return result


def benchmark_spectral_vs_fd(
    spatial_shape: Tuple[int, int, int] = (24, 28, 20),
    batch_size: int = 32,
    n_channels: int = 8,
    n_iters: int = 100,
    dx_mm: float = 8.0,
    device: str = "cuda",
) -> Dict[str, Any]:
    from src.pipeline.stage4_dynamics.gbm_biophysical import FiniteDifference3D
    from src.pipeline.stage4_dynamics.spectral_laplacian import SpectralLaplacian3D

    spec_lap = SpectralLaplacian3D(spatial_shape=spatial_shape, dx_mm=dx_mm).to(device)
    u = torch.randn(batch_size, n_channels, *spatial_shape, device=device, dtype=torch.bfloat16)

    for _ in range(5):
        _ = spec_lap(u)
        _ = FiniteDifference3D.laplacian(u, dx_mm)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = FiniteDifference3D.laplacian(u, dx_mm)
    torch.cuda.synchronize()
    fd_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = spec_lap(u)
    torch.cuda.synchronize()
    spec_time = time.perf_counter() - t0

    return {
        "fd_time_ms": round(fd_time / n_iters * 1000, 3),
        "spectral_time_ms": round(spec_time / n_iters * 1000, 3),
        "speedup": round(fd_time / spec_time, 2),
        "n_iters": n_iters,
        "shape": f"{batch_size}x{n_channels}x{'x'.join(map(str, spatial_shape))}",
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Horizon Scaling & Profiling Benchmark")
    parser.add_argument("--ngpus", type=int, default=1)
    parser.add_argument("--phases", type=str, default="A,B,C")
    parser.add_argument("--use-fsdp", action="store_true")
    parser.add_argument("--use-compile", action="store_true")
    parser.add_argument("--no-compile-b", action="store_true")
    parser.add_argument("--use-spectral", action="store_true")
    parser.add_argument("--batch-a", type=int, default=8)
    parser.add_argument("--batch-b", type=int, default=32)
    parser.add_argument("--batch-c", type=int, default=24)
    parser.add_argument("--grad-accum-b", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--feature-size", type=int, default=48)
    parser.add_argument("--vol-shape", type=str, default="4,128,128,64")
    parser.add_argument("--vol-shape-b", type=str, default="256,256,128")
    parser.add_argument("--latent-input-shape", type=str, default="16,32,32,16")
    parser.add_argument("--l2-channels", type=int, default=512)
    parser.add_argument("--pde-shape", type=str, default="24,28,20")
    parser.add_argument("--dx-mm", type=float, default=8.0)
    # Milestone 1: Real HDF5 DataLoader options
    parser.add_argument("--data-mode", choices=["synthetic", "hdf5"], default="synthetic")
    parser.add_argument("--vds-path", type=str, default="data/hdf5/horizon_master.vds.h5")
    parser.add_argument("--hdf5-cohorts", type=str, default="lumiere")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    # Milestone 2: Pretrained checkpoint options
    parser.add_argument("--pretrained-a", type=str, default=None)
    parser.add_argument("--pretrained-b", type=str, default=None)
    parser.add_argument("--pretrained-c", type=str, default=None)
    # Output & microbench
    parser.add_argument("--output-dir", type=str, default="/e/scratch/numedai-scale/mitura1/horizon_profiling/scaling")
    parser.add_argument("--run-label", type=str, default=None)
    parser.add_argument("--run-spectral-micro", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rank, world_size, local_rank = setup_distributed()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    hostnames: List[str] = [socket.gethostname()]
    if dist.is_initialized():
        gathered = [None] * world_size
        dist.all_gather_object(gathered, socket.gethostname())
        hostnames = sorted(set(gathered))

    run_label = args.run_label or f"{world_size}gpu"
    output_dir = os.path.join(args.output_dir, run_label)
    if is_main_rank():
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"HORIZON SCALING BENCHMARK | GPUs={world_size} | Nodes={len(hostnames)} ({hostnames}) | Mode={args.data_mode}")

    results: Dict[str, Any] = {
        "run_label": run_label,
        "ngpus": world_size,
        "nnodes": len(hostnames),
        "nodes": hostnames,
        "device": torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu",
        "config": {
            "data_mode": args.data_mode,
            "use_fsdp": args.use_fsdp,
            "use_compile": args.use_compile,
            "use_spectral": args.use_spectral,
            "batch_a": args.batch_a,
            "batch_b": args.batch_b,
            "batch_c": args.batch_c,
            "grad_accum_b": args.grad_accum_b,
            "max_steps": args.max_steps,
            "pretrained_a": args.pretrained_a,
            "pretrained_b": args.pretrained_b,
            "pretrained_c": args.pretrained_c,
            "num_workers": args.num_workers,
        },
        "phases": {},
    }

    selected_phases = [p.strip().upper() for p in args.phases.split(",")]
    vol_shape = tuple(int(x) for x in args.vol_shape.split(","))
    vol_shape_b = tuple(int(x) for x in args.vol_shape_b.split(","))
    latent_input_shape = tuple(int(x) for x in args.latent_input_shape.split(","))
    pde_shape = tuple(int(x) for x in args.pde_shape.split(","))
    cohorts = tuple(c.strip() for c in args.hdf5_cohorts.split(",") if c.strip())

    if "A" in selected_phases:
        with phase_timer("Phase A: SwinUNETR / VoComni-H Encoder"):
            results["phases"]["A"] = benchmark_phase_a(
                batch_size=args.batch_a,
                vol_shape=vol_shape,
                feature_size=args.feature_size,
                n_steps=args.max_steps,
                use_fsdp=args.use_fsdp,
                use_compile=args.use_compile,
                pretrained_a=args.pretrained_a,
                data_mode=args.data_mode,
                vds_path=args.vds_path,
                hdf5_cohorts=cohorts,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                device=device,
            )

    if "B" in selected_phases:
        with phase_timer("Phase B: 756M Causal VAE"):
            results["phases"]["B"] = benchmark_phase_b(
                batch_size=args.batch_b,
                grad_accum=args.grad_accum_b,
                n_steps=args.max_steps,
                use_fsdp=args.use_fsdp,
                use_compile=(args.use_compile and not args.no_compile_b),
                latent_input_shape=latent_input_shape,
                l2_channels=args.l2_channels,
                pretrained_b=args.pretrained_b,
                data_mode=args.data_mode,
                vds_path=args.vds_path,
                hdf5_cohorts=cohorts,
                vol_shape_b=vol_shape_b,
                num_workers=args.num_workers,
                prefetch_factor=args.prefetch_factor,
                device=device,
            )

    if "C" in selected_phases:
        with phase_timer("Phase C: ODE Solver (Spectral Laplacian)"):
            results["phases"]["C"] = benchmark_phase_c(
                batch_size=args.batch_c,
                n_steps=args.max_steps,
                use_spectral=args.use_spectral,
                pde_shape=pde_shape,
                dx_mm=args.dx_mm,
                pretrained_c=args.pretrained_c,
                device=device,
            )

    if args.run_spectral_micro and is_main_rank():
        with phase_timer("Micro-benchmark: Spectral vs FD Laplacian"):
            results["spectral_vs_fd"] = benchmark_spectral_vs_fd(device=device)

    if is_main_rank():
        summary_path = os.path.join(output_dir, "scaling_results.json")
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {summary_path}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
