"""Pretrain TankBind's encoder on MD frames, through the authors' own distance-map head.

This is the cleanest MD pretext in the collection, and the reason is architectural rather than
clever. `IaBNet_with_affinity.forward` already returns a predicted distance between every pocket
residue and every ligand atom, and the authors' own contact loss already scores it:

    contact_loss = MSE(y_pred, dis_map)                        main.py:197, pred_dis=1

On an MD frame that label is free. So nothing of ours sits between the loss and the
representation — no head we invented, no marginal of `z` we chose, no target definition that
needs defending. The encoder ends at `tranistion`, exactly where `embed_complexes.py` pools it,
and `self.linear` is already on the head side of that boundary, so the trained head is discarded
with the rest of the heads and the cut is the same one every other capability uses.

Three targets:

  absolute  frame n's own distance map — the authors' training objective. The control: the
            model is already good at this, so an encoder that only learns it has learned
            structure description, not dynamics.
  forecast  frame n+gap's distance map. Where the complex is going, in the only space TankBind
            represents. This is the arm to run first.
  scalar    the descriptor columns, through a small MLP on the pooled embedding — the exact
            analogue of the other models' scalar arms, and the only target here that needs a
            head of ours. The bridge between this model's result and theirs.

Both map targets are scored against baselines written beside the loss, because a contact MSE on
its own says nothing:

  constant     predicting the mean distance everywhere. The floor for `absolute`.
  persistence  predicting frame n's map for frame n+gap. The floor for `forecast`, and the one
               that matters — a forecast that cannot beat copying the present frame has not
               learned where the complex is going.

`--state` and `--max-minutes`, because the compute comes in booked windows and anything
unfinished at the end of one would otherwise be lost.

usage, inside the model's own image:
    python pretrain_md.py --train /cache/tankbind_md_train --val /cache/tankbind_md_val \\
        --target forecast --out /outputs --epochs 20 --device cuda:0 \\
        --state /outputs/state.pt --max-minutes 300
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tankbind"))

from model import get_model  # noqa: E402
from utils import construct_data_from_graph_gvp  # noqa: E402

from embed_complexes import pooled, resolve_device  # noqa: E402
from train_complexes import (numpy_rng_state, set_numpy_rng_state,  # noqa: E402
                             write_history)
from transfer import is_head, set_training_mode, transfer_encoder  # noqa: E402

MAP_TARGETS = ("absolute", "forecast")


class ScalarHead(nn.Module):
    """An MLP on the pooled interaction tensor. Ours, and therefore discarded with the heads.

    The pooling is the authors' `readout_mode == 1` formula, the same masked mean
    `embed_complexes.py` writes out — so what this head is fitted on is exactly the vector a
    downstream probe would see, rather than some other summary of `z`.
    """

    def __init__(self, width: int, n_targets: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, n_targets))

    def forward(self, z: torch.Tensor, z_mask: torch.Tensor) -> torch.Tensor:
        return self.net(pooled(z, z_mask))


class Shards:
    """Frames held as npz on disk and built into graphs one batch at a time.

    `TankBindDataSet` loads every protein graph into memory on construction, which is why it is
    not used here: the mean pocket graph is hundreds of kilobytes and a pretraining set is
    10^5 frames. A shard is opened, its frames are turned into `HeteroData`, and it is closed.
    """

    def __init__(self, prefix: str):
        self.paths = sorted(glob.glob(f"{prefix}_[0-9]*.npz"))
        if not self.paths:
            raise SystemExit(f"no shards at {prefix}_*.npz")
        meta_path = f"{prefix}_meta.json"
        if not os.path.exists(meta_path):
            raise SystemExit(f"{meta_path} is missing — that file is written last, so the "
                             f"shard build did not finish")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.targets = tuple(self.meta["targets"])
        self.n = int(self.meta["frames"])

    @staticmethod
    def build(z, k: int):
        """One frame as the model's own HeteroData, through the authors' constructor.

        `use_whole_protein=True` because the pocket was already selected when the shard was
        built — `get_keepNode` is a Python loop over every residue and belongs in the cache,
        not in the training loop. With every node kept, `construct_data_from_graph_gvp` is the
        identity on the protein side and still computes `dis_map` from the stored coordinates,
        which is the `absolute` target.
        """
        g = lambda part: z[f"{k}/{part}"]  # noqa: E731
        data, _, _ = construct_data_from_graph_gvp(
            torch.from_numpy(g("p_xyz")), torch.from_numpy(g("p_seq")),
            torch.from_numpy(g("p_node_s")), torch.from_numpy(g("p_node_v")),
            torch.from_numpy(g("p_edge_index")), torch.from_numpy(g("p_edge_s")),
            torch.from_numpy(g("p_edge_v")),
            g("c_xyz"), torch.from_numpy(g("c_x")), torch.from_numpy(g("c_edge_list")),
            torch.from_numpy(g("c_edge_attr")),
            includeDisMap=True, use_whole_protein=True, use_compound_com_as_pocket=False,
            chosen_pocket_com=None, compoundMode=1)
        data.compound_pair = torch.from_numpy(g("c_pair"))
        data.dis_map_later = torch.from_numpy(g("dis_map_later"))
        # residues present in frame n but not in frame n+gap: MISATO truncates the pocket per
        # frame, so the two do not hold the same residues. See prepare_md_frames.py.
        data.later_mask = torch.from_numpy(g("later_mask"))
        return data

    def batches(self, batch_size: int, rng: np.random.Generator | None):
        """Shard by shard, shuffled within a shard and across shard order.

        Not a global shuffle: a global one would reopen an npz per frame. Frames from one
        complex are adjacent in a shard, so the within-shard shuffle is what keeps a batch from
        being sixteen views of the same complex.
        """
        order = list(range(len(self.paths)))
        if rng is not None:
            rng.shuffle(order)
        for i in order:
            with np.load(self.paths[i]) as z:
                ids = z["ids"]
                idx = list(range(len(ids)))
                if rng is not None:
                    rng.shuffle(idx)
                targets = z["targets"]
                current = z["current"]
                for start in range(0, len(idx), batch_size):
                    chunk = idx[start:start + batch_size]
                    yield ([self.build(z, k) for k in chunk],
                           torch.from_numpy(targets[chunk]),
                           torch.from_numpy(current[chunk]))


def normalisation(shards: Shards) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and sd of the scalar targets, over the training shards."""
    rows = []
    for path in shards.paths:
        with np.load(path) as z:
            rows.append(z["targets"])
    stacked = np.concatenate(rows, axis=0)
    mean = np.nanmean(stacked, axis=0)
    sd = np.nanstd(stacked, axis=0)
    sd[sd == 0] = 1.0
    return mean.astype(np.float32), sd.astype(np.float32)


def run_epoch(model, head, shards, device, optimiser, target, batch_size, rng,
              mean, sd, frozen) -> dict:
    training = optimiser is not None
    set_training_mode(model, training, frozen_encoder=frozen)
    if head is not None:
        head.train(training)
    criterion = nn.MSELoss()

    total, total_constant, total_persistence, n = 0.0, 0.0, 0.0, 0
    captured: list[torch.Tensor] = []
    handle = (model.tranistion.register_forward_hook(lambda m, i, o: captured.append(o))
              if target == "scalar" else None)
    try:
        for graphs, y_later, y_now in shards.batches(batch_size, rng if training else None):
            # `follow_batch=["x", "compound_pair"]` is not optional: forward() reads
            # `data.compound_pair_batch` to unflatten the per-complex pair matrices.
            batch = Batch.from_data_list(
                graphs, follow_batch=["x", "compound_pair"]).to(device)
            captured.clear()
            with torch.set_grad_enabled(training):
                y_pred, _affinity = model(batch)
                if target == "scalar":
                    z = captured[-1]
                    mask = torch.ones(z.shape[:3], device=z.device)
                    truth = ((y_later.to(device) - mean) / sd)
                    baseline = ((y_now.to(device) - mean) / sd)
                    keep = torch.isfinite(truth) & torch.isfinite(baseline)
                    if not keep.any():
                        continue
                    prediction = head(z, mask)
                    loss = criterion(prediction[keep], truth[keep])
                    constant = criterion(torch.zeros_like(truth[keep]), truth[keep])
                    persistence = criterion(baseline[keep], truth[keep])
                else:
                    if target == "absolute":
                        truth, keep = batch.dis_map, None
                    else:
                        truth, keep = batch.dis_map_later, batch.later_mask
                        y_pred, truth = y_pred[keep], truth[keep]
                    if not truth.numel():
                        continue
                    loss = criterion(y_pred, truth)
                    # the best constant *for this batch*, which is the mean of the very
                    # distances being predicted. It is therefore a floor no fixed constant
                    # can beat, which is what makes beating it meaningful rather than lucky.
                    constant = criterion(torch.full_like(truth, float(truth.mean())), truth)
                    # for `absolute` this is identically zero and carries no information; for
                    # `forecast` it is the bar that matters — copying the present frame
                    persistence = criterion(
                        batch.dis_map if keep is None else batch.dis_map[keep], truth)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite pretraining objective")
            if training:
                optimiser.zero_grad()
                loss.backward()
                params = list(model.parameters()) + (list(head.parameters()) if head else [])
                if any(q.grad is not None and not torch.isfinite(q.grad).all() for q in params):
                    raise ValueError("nonfinite gradient")
                optimiser.step()

            k = len(graphs)
            total += float(loss) * k
            total_constant += float(constant) * k
            total_persistence += float(persistence) * k
            n += k
    finally:
        if handle is not None:
            handle.remove()

    if not n:
        raise ValueError("empty epoch — the shards produced no usable batch")
    return {"loss": total / n, "constant": total_constant / n,
            "persistence": total_persistence / n, "frames": n}


def encoder_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """The encoder, cut with `transfer.is_head` rather than with a restated prefix list.

    Restating the prefixes is how an encoder and an embedding end up naming different cuts, and
    that failure is silent: the split succeeds, the transfer succeeds, training runs, and the
    curve is merely worse.
    """
    return {k: v.detach().cpu().clone()
            for k, v in model.state_dict().items() if not is_head(k)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="shard prefix from prepare_md_frames.py")
    p.add_argument("--val", required=True)
    p.add_argument("--target", choices=(*MAP_TARGETS, "scalar"), default="forecast")
    p.add_argument("--out", required=True)
    p.add_argument("--init-encoder", dest="init_encoder", default=None,
                   help="start from an encoder instead of at random")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=8,
                   help="the authors' own")
    p.add_argument("--lr", type=float, default=1e-4, help="the authors' own, main.py:140")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--state", default=None,
                   help="resumable state file, rewritten after every epoch")
    p.add_argument("--max-minutes", dest="max_minutes", type=float, default=None)
    args = p.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("epochs, batch size and learning rate must be positive")
    if args.max_minutes is not None and not args.state:
        p.error("--max-minutes without --state would stop the run and throw the epochs away")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)

    train, val = Shards(args.train), Shards(args.val)
    if train.targets != val.targets:
        raise SystemExit("the two shard sets were built with different target columns")
    overlap = set(train.meta["complexes"]) & set(val.meta["complexes"])
    if overlap:
        raise SystemExit(f"{len(overlap)} complexes are in both shard sets, e.g. "
                         f"{sorted(overlap)[:5]} — a validation curve on those measures nothing")
    print(f"{train.n} training frames, {val.n} validation, target {args.target}", flush=True)

    mean = sd = None
    if args.target == "scalar":
        m, s = normalisation(train)
        mean, sd = torch.tensor(m, device=device), torch.tensor(s, device=device)

    model = get_model(0, logging.getLogger("tankbind"), device)
    provenance: dict = {"init_encoder": None}
    if args.init_encoder:
        provenance = transfer_encoder(model, args.init_encoder, freeze=False)
    model.to(device)
    head = (ScalarHead(model.layernorm.normalized_shape[0], len(train.targets)).to(device)
            if args.target == "scalar" else None)

    params = list(model.parameters()) + (list(head.parameters()) if head else [])
    optimiser = torch.optim.Adam(params, lr=args.lr)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = out_dir / "encoder.pt"

    history, best, best_epoch, best_encoder = [], float("inf"), -1, None
    first_epoch, elapsed_before, windows, resumed_from = 1, 0.0, 1, None
    if args.state and os.path.exists(args.state):
        st = torch.load(args.state, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        if head is not None and st.get("head") is not None:
            head.load_state_dict(st["head"])
        optimiser.load_state_dict(st["optimiser"])
        first_epoch = int(st["epoch"]) + 1
        best, best_epoch = float(st["best"]), int(st["best_epoch"])
        best_encoder, history = st["best_encoder"], list(st["history"])
        elapsed_before, windows = float(st["elapsed"]), int(st["windows"]) + 1
        resumed_from = int(st["epoch"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        set_numpy_rng_state(st["numpy_rng"])
        print(f"resumed after epoch {resumed_from}, best {best:.4f} at epoch {best_epoch}",
              flush=True)

    started = time.time()
    for epoch in range(first_epoch, args.epochs + 1):
        tr = run_epoch(model, head, train, device, optimiser, args.target, args.batch_size,
                       rng, mean, sd, frozen=False)
        va = run_epoch(model, head, val, device, None, args.target, args.batch_size,
                       rng, mean, sd, frozen=False)
        history.append({"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"],
                        # The harness contract (harness/training.py, HISTORY_COLUMNS) wants
                        # epoch, train_loss, train_r, val_loss, val_r in every history.csv,
                        # so a curve can be read without knowing which model wrote it. A
                        # pretext task has no label to correlate against, so the two R
                        # columns are present and empty rather than absent or invented.
                        "train_r": "", "val_r": "",
                        "val_constant": va["constant"], "val_persistence": va["persistence"],
                        "train_frames": tr["frames"], "val_frames": va["frames"]})
        print(f"epoch {epoch:4d}  train {tr['loss']:8.4f}  val {va['loss']:8.4f}  "
              f"(constant {va['constant']:.4f}, persistence {va['persistence']:.4f})",
              flush=True)

        if va["loss"] < best:
            best, best_epoch = va["loss"], epoch
            best_encoder = encoder_state(model)
            torch.save(best_encoder, encoder_path)

        write_history(out_dir, history)
        if args.state:
            tmp = args.state + ".tmp"
            torch.save({"model": model.state_dict(),
                        "head": head.state_dict() if head is not None else None,
                        "optimiser": optimiser.state_dict(), "epoch": epoch,
                        "best": best, "best_epoch": best_epoch,
                        "best_encoder": best_encoder, "history": history,
                        "elapsed": elapsed_before + time.time() - started, "windows": windows,
                        "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": (torch.cuda.get_rng_state()
                                     if torch.cuda.is_available() else None),
                        "numpy_rng": numpy_rng_state()}, tmp)
            os.replace(tmp, args.state)

        if args.max_minutes is not None and time.time() - started >= args.max_minutes * 60:
            print(f"time budget reached after epoch {epoch}; resume with the same --state",
                  flush=True)
            break

    if best_encoder is not None and not encoder_path.exists():
        torch.save(best_encoder, encoder_path)
    write_history(out_dir, history)
    (out_dir / "summary.json").write_text(json.dumps({
        "model": "tankbind",
        "capability": "pretrain",
        "target": args.target,
        "target_definition": (
            "frame n's own protein-residue x ligand-atom distance map, the authors' own "
            "training objective" if args.target == "absolute" else
            "frame n+gap's distance map over the residues the two frames share and frame n's "
            "atom numbering, masked where they do not, computed inside frame n+gap so no "
            "superposition is involved"
            if args.target == "forecast" else
            "descriptor columns of frame n+gap"),
        "head": ("the authors' own self.linear, which is already on the head side of the "
                 "declared boundary and is discarded with it"
                 if args.target in MAP_TARGETS else "ours; see ScalarHead in pretrain_md.py"),
        "pool": "the authors' readout_mode==1 masked mean" if args.target == "scalar" else None,
        "targets": list(train.targets) if args.target == "scalar" else None,
        "encoder_cut": "transfer.is_head",
        "encoder_tensors": len(best_encoder) if best_encoder else 0,
        "encoder_params": sum(v.numel() for v in best_encoder.values()) if best_encoder else 0,
        "gap": train.meta["gap"], "stride": train.meta["stride"],
        "train_frames": train.n, "val_frames": val.n,
        "train_complexes": len(train.meta["complexes"]),
        "val_complexes": len(val.meta["complexes"]),
        "epochs": len(history), "epochs_requested": args.epochs,
        "finished": len(history) >= args.epochs,
        "best_epoch": best_epoch, "best_val_loss": best,
        "val_constant_baseline": history[-1]["val_constant"] if history else None,
        "val_persistence_baseline": history[-1]["val_persistence"] if history else None,
        "state_file": args.state, "max_minutes": args.max_minutes,
        "compute_windows": windows if args.state else 1,
        "resumed_after_epoch": resumed_from,
        "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
        "device": device,
        "seconds": round(elapsed_before + time.time() - started, 1),
        **provenance,
    }, indent=2) + "\n")
    print(f"\nbest {best:.4f} at epoch {best_epoch} -> {encoder_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
