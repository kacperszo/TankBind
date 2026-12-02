"""Train TankBind on its two published objectives, or fine-tune it from a transferred encoder.

The authors' `tankbind/main.py` trains this model and stays the reference for what training
means here. What it wants is their preprocessed dataset — decoy pockets from p2rank, a sampled
subset per epoch, warm-up phases — and what a trainer here is handed is a directory of
complexes and a csv of labels. So the *data* comes from `embed_complexes.py`'s featurisation
and the *loss* comes from theirs, unchanged:

    contact_loss  = MSE(y_pred, dis_map)                      main.py:197, pred_dis=1
    affinity_loss = relative_k * MSE(affinity_pred, affinity) main.py:215
    loss          = contact_loss + affinity_loss

with `relative_k` ramping exponentially to `--relative-k` over `--warm-up-epochs`, exactly as
`relative_k_mode=0` does. Their default `affinity_loss_mode=1` uses `my_affinity_criterion`,
which penalises decoy pockets asymmetrically — with `mask` all true it *is* MSE
(`utils.py:124`), and every pocket here is the native one, so the two coincide. Recorded in
`summary.json` rather than left as a silent equivalence.

**Every pocket is native, and that is a real difference from their training.** p2rank is not
run: each complex ships its bound ligand, so the pocket centre is the ligand centroid and
`use_compound_com` is true during training. Validation uses a fresh RDKit conformer
and the rounded crystal pocket centre, matching inference, and scores affinity only. TankBind's affinity head was trained to rank the native
pocket above decoys, and nothing here presents it with a decoy. A model trained this way is
being asked an easier question than the published one.

usage:
    python train_complexes.py --complexes /data --labels /splits/train.csv \
        --val-labels /splits/val.csv --out /outputs --cache /cache --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from Bio.PDB import PDBParser
from rdkit import RDLogger
from torch_geometric.loader import DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tankbind"))

from data import TankBindDataSet  # noqa: E402
from feature_utils import (extract_torchdrug_feature_from_mol,  # noqa: E402
                           get_clean_res_list, get_protein_feature)
from model import get_model  # noqa: E402

from embed_complexes import (read_ligand, rdkit_conformer,  # noqa: E402
                             resolve_device, trim_bond_features)
from transfer import set_training_mode, transfer_encoder  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def featurise(complexes: str, labels: dict[str, float], *, validation=False,
              conformer_seed=0, conformer_dir=None, max_drop=0.01):
    """Crystal training targets; inference-compatible RDKit validation inputs."""
    parser = PDBParser(QUIET=True)
    protein_dict, compound_dict, rows, failed = {}, {}, [], []

    for cid in tqdm(sorted(labels), desc="Featurising"):
        d = os.path.join(complexes, cid)
        if not os.path.isdir(d):
            failed.append(f"{cid}: no directory")
            continue
        try:
            structure = parser.get_structure(cid, os.path.join(d, f"{cid}_protein.pdb"))
            res_list = get_clean_res_list(structure.get_residues(), verbose=False,
                                          ensure_ca_exist=True)
            protein_dict[cid] = get_protein_feature(res_list)

            mol = read_ligand(d, cid)
            featurised = (rdkit_conformer(mol, cid, str(conformer_dir), conformer_seed)
                          if validation else mol)
            coords, node_f, edge_list, edge_f, pair_dis = extract_torchdrug_feature_from_mol(
                featurised, has_LAS_mask=True)
            compound_dict[cid] = (coords, node_f, edge_list, trim_bond_features(edge_f), pair_dis)

            centre = mol.GetConformer().GetPositions().mean(axis=0)
            if validation:
                # Match embed_complexes.py's serialization, including boundary rounding.
                centre = np.array([float(f"{v:.3f}") for v in centre])
            rows.append({"protein_name": cid, "compound_name": cid, "pdb": cid,
                         "affinity": labels[cid], "pocket_com": centre.reshape(1, 3),
                         "use_compound_com": not validation,
                         "group": "valid" if validation else "train"})
        except Exception as e:
            failed.append(f"{cid}: {type(e).__name__}: {e}")

    # A complex that cannot be featurised is dropped, not fatal -- but only within a cap, so a
    # systematic breakage cannot arrive dressed as a slightly smaller training set. The cap was
    # set after measuring the real rate: on 2026-12-02, 16 of 16,379 PDBbind training complexes
    # (0.098%) survive every fix in this fork, all of them ligands whose mol2 gives RDKit a
    # `BondType.UNSPECIFIED` that TankBind's bond featuriser has no slot for. Inventing a slot
    # would change the featuriser the CASF golden is reproduced with, so they are dropped.
    #
    # This is NOT the policy for an evaluation set, where a missing complex changes the score
    # being compared. `embed_complexes.py` still refuses to drop anything.
    kept = len(rows)
    if failed and kept and len(failed) / (kept + len(failed)) > max_drop:
        raise ValueError(f"{len(failed)} of {kept + len(failed)} complexes failed to featurise, "
                         f"above the {max_drop:.1%} cap -- this is a breakage, not attrition: "
                         + "; ".join(failed))
    if failed:
        print(f"dropped {len(failed)} of {kept + len(failed)} complexes that could not be "
              f"featurised ({len(failed) / (kept + len(failed)):.3%})")
    return pd.DataFrame(rows), protein_dict, compound_dict, failed


def read_labels(labels_path):
    labels = {}
    with open(labels_path) as f:
        reader = csv.DictReader(f)
        if not {"complex_id", "y_true"}.issubset(reader.fieldnames or []):
            raise ValueError("labels require complex_id,y_true")
        for row in reader:
            cid = (row["complex_id"] or "").strip()
            value = float(row["y_true"])
            if not cid or Path(cid).name != cid or cid in {".", ".."} or cid in labels:
                raise ValueError(f"invalid or duplicate complex_id: {cid!r}")
            if not np.isfinite(value):
                raise ValueError(f"nonfinite label: {cid}")
            labels[cid] = value
    if not labels:
        raise ValueError("empty labels")
    return labels


def cache_identity(complexes, labels, validation, conformer_seed):
    # A split basename cannot identify its contents or the input protocol. Hash actual
    # source files too, so replacing coordinates under the same ID cannot reuse features.
    digest = hashlib.sha256()
    protocol = {"version": 2, "validation": validation,
                "conformer_seed": conformer_seed if validation else None,
                "labels": sorted(labels.items())}
    digest.update(json.dumps(protocol, sort_keys=True).encode())
    for cid in sorted(labels):
        for suffix in ("protein.pdb", "ligand.mol2", "ligand.sdf"):
            path = Path(complexes) / cid / f"{cid}_{suffix}"
            digest.update(f"{cid}/{suffix}:".encode())
            if path.exists():
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            else:
                digest.update(b"absent")
    return digest.hexdigest()


def build_dataset(root: str, complexes: str, labels_path: str, *, validation=False,
                  conformer_seed=0):
    labels = read_labels(labels_path)
    identity = cache_identity(complexes, labels, validation, conformer_seed)
    root = Path(root) / ("rdkit-val-v2-" if validation else "crystal-train-v2-") / identity
    processed = root / "processed" / "data.pt"
    dropped_file = root / "dropped.json"
    if processed.exists():
        dataset = TankBindDataSet(str(root))
        print(f"reusing {processed}: {len(dataset)} complexes")
        # The drop list lives beside the cache rather than only in the run that built it, or
        # every later draw reusing this cache would report a training set it cannot account for.
        return dataset, json.loads(dropped_file.read_text()) if dropped_file.exists() else []
    conformer_dir = root / "rdkit_ligands"
    conformer_dir.mkdir(parents=True, exist_ok=True)
    info, protein_dict, compound_dict, dropped = featurise(
        complexes, labels, validation=validation, conformer_seed=conformer_seed,
        conformer_dir=conformer_dir)
    # Written before the dataset, not after: `processed/data.pt` existing is what makes this
    # cache reusable, so a crash between the two would leave a reusable cache whose drop list
    # had never been recorded and every later draw would report a set it cannot account for.
    dropped_file.write_text(json.dumps(dropped, indent=1))
    dataset = TankBindDataSet(str(root), data=info, protein_dict=protein_dict,
                              compound_dict=compound_dict)
    return dataset, dropped


def run_epoch(model, loader, device, optimiser, relative_k, frozen) -> dict:
    """One pass, with the authors' two losses. `optimiser=None` means validation."""
    training = optimiser is not None
    set_training_mode(model, training, frozen_encoder=frozen)
    contact_criterion = nn.MSELoss()
    affinity_criterion = nn.MSELoss()

    total_contact, total_affinity, n = 0.0, 0.0, 0
    preds, trues = [], []

    for data in loader:
        data = data.to(device)
        with torch.set_grad_enabled(training):
            y_pred, affinity_pred = model(data)
            # real_y_mask is all-true here — every pocket is the native one — but the mask is
            # applied anyway so this line stays the authors' line rather than a simplification
            # that would quietly be wrong the moment decoys are introduced.
            if training:
                mask = data.real_y_mask
                dis_map, y_masked = data.dis_map[mask], y_pred[mask]
                contact_loss = (contact_criterion(y_masked, dis_map) if len(dis_map)
                                else torch.zeros((), device=device))
            else:
                # RDKit coordinates are model inputs, never crystal distance targets.
                contact_loss = torch.zeros((), device=device)
            affinity_loss = relative_k * affinity_criterion(affinity_pred, data.affinity)
            objective = contact_loss + affinity_loss
            if not torch.isfinite(objective) or not torch.isfinite(affinity_pred).all():
                raise ValueError("nonfinite training/validation objective or predictions")
        if training:
            optimiser.zero_grad()
            objective.backward()
            if any(q.grad is not None and not torch.isfinite(q.grad).all()
                   for q in model.parameters()):
                raise ValueError("nonfinite gradient")
            optimiser.step()

        batch_n = int(data.affinity.shape[0])
        total_contact += float(contact_loss) * batch_n
        total_affinity += float(affinity_criterion(affinity_pred, data.affinity)) * batch_n
        n += batch_n
        preds.append(affinity_pred.detach().cpu().numpy().ravel())
        trues.append(data.affinity.detach().cpu().numpy().ravel())

    if not n:
        raise ValueError("empty training/validation loader")
    p, t = np.concatenate(preds), np.concatenate(trues)
    r = float(np.corrcoef(p, t)[0, 1]) if len(p) > 1 and p.std() and t.std() else float("nan")
    return {"loss": total_affinity / max(n, 1), "contact": total_contact / n if training else None,
            "r": r, "rmse": float(np.sqrt(((p - t) ** 2).mean()))}


def numpy_rng_state() -> dict:
    """numpy's legacy MT19937 state, in types `weights_only=True` will load back.

    `np.random.get_state()` hands back a numpy array, and `torch.load(..., weights_only=True)`
    refuses to reconstruct one — it allows tensors and plain Python scalars and nothing else.
    Carrying the key as a tensor keeps the state exact while keeping the strict loader, which
    matters because a resume file is a checkpoint like any other: it is pickle, and it is
    opened by whatever picks the run back up.
    """
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {"kind": kind, "keys": torch.tensor(keys.astype(np.int64)), "pos": int(pos),
            "has_gauss": int(has_gauss), "cached_gaussian": float(cached)}


def set_numpy_rng_state(state: dict) -> None:
    np.random.set_state((state["kind"], state["keys"].numpy().astype(np.uint32),
                         int(state["pos"]), int(state["has_gauss"]),
                         float(state["cached_gaussian"])))


def write_history(out_dir: Path, history: list) -> None:
    """After every epoch, not once at the end — a window that is cut off still has its curve."""
    if not history:
        return
    with (out_dir / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--complexes", required=True)
    p.add_argument("--labels", required=True, help="csv with complex_id,y_true")
    p.add_argument("--val-labels", dest="val_labels", default=None)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--workdir", default="/tmp/tankbind-train",
                   help="where datasets are processed when --cache is not given")
    p.add_argument("--cache", default=None)
    p.add_argument("--init-weights", dest="init_weights", default=None,
                   help="start from a published checkpoint rather than from scratch")
    p.add_argument("--init-encoder", dest="init_encoder", default=None,
                   help="encoder-only .pt (no head tensors)")
    p.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8, help="the authors' own")
    p.add_argument("--lr", type=float, default=1e-4, help="the authors' own, main.py:140")
    p.add_argument("--relative-k", dest="relative_k", type=float, default=0.01,
                   help="weight on the affinity loss once warmed up; the authors' default")
    p.add_argument("--warm-up-epochs", dest="warm_up_epochs", type=int, default=15,
                   help="epochs over which relative_k reaches its full value, doubling each "
                        "epoch as relative_k_mode=0 does")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--conformer-seed", type=int, default=0,
                   help="validation RDKit seed; independent of training seed, matches inference")
    p.add_argument("--device", default="cpu")
    p.add_argument("--state", default=None,
                   help="resumable state file, rewritten after every epoch. Compute here comes "
                        "in booked windows; without this a run cut off at the end of one loses "
                        "every epoch it had done")
    p.add_argument("--max-minutes", dest="max_minutes", type=float, default=None,
                   help="stop cleanly after the first epoch that crosses this, having written "
                        "--state; resume with the same command")
    args = p.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("epochs, batch size and learning rate must be positive")
    if not np.isfinite(args.relative_k) or args.relative_k < 0 or args.warm_up_epochs < 0:
        p.error("relative-k and warm-up-epochs must be nonnegative and finite")
    if not 0 <= args.conformer_seed <= 2147483647:
        p.error("conformer seed must be in [0, 2147483647]")
    if args.max_minutes is not None and (not np.isfinite(args.max_minutes)
                                         or args.max_minutes <= 0):
        p.error("max-minutes must be positive and finite")
    if args.max_minutes is not None and not args.state:
        p.error("--max-minutes without --state would stop the run and throw the epochs away")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)

    root = args.cache or args.workdir
    train_ds, train_dropped = build_dataset(os.path.join(root, Path(args.labels).stem),
                                            args.complexes, args.labels)
    val_ds, val_dropped = (build_dataset(os.path.join(root, Path(args.val_labels).stem),
                                         args.complexes, args.val_labels, validation=True,
                                         conformer_seed=args.conformer_seed)
                           if args.val_labels else (None, []))
    print(f"{len(train_ds)} training complexes"
          + (f", {len(val_ds)} validation" if val_ds else ""))

    follow = ["x", "compound_pair"]
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, follow_batch=follow)
    val_dl = (DataLoader(val_ds, batch_size=1, shuffle=False, follow_batch=follow)
              if val_ds else None)

    model = get_model(0, logging.getLogger("tankbind"), device)
    if args.init_weights:
        model.load_state_dict(torch.load(args.init_weights, map_location=device,
                                         weights_only=True))
        print(f"started from {args.init_weights}")

    provenance: dict = {"init_encoder": None, "frozen_params": 0}
    if args.init_encoder:
        provenance = transfer_encoder(model, args.init_encoder, args.freeze_encoder)
    elif args.freeze_encoder:
        raise SystemExit("--freeze-encoder without --init-encoder would fit the heads against a "
                         "random representation; that is not an experiment")
    model.to(device)

    optimiser = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=args.lr)

    out = Path(args.out)
    out_dir = out.parent if out.suffix == ".pt" else out
    model_path = out if out.suffix == ".pt" else out / "model.pt"
    out_dir.mkdir(parents=True, exist_ok=True)

    history, best, best_epoch, best_model = [], float("inf"), -1, None
    first_epoch, elapsed_before, windows, resumed_from = 1, 0.0, 1, None
    if args.state and os.path.exists(args.state):
        # weights_only=True: a resume file is still pickle, and the thing that opens it is
        # whatever picks the run back up after the window closed.
        st = torch.load(args.state, map_location=device, weights_only=True)
        model.load_state_dict(st["model"])
        optimiser.load_state_dict(st["optimiser"])
        first_epoch = int(st["epoch"]) + 1
        best, best_epoch = float(st["best"]), int(st["best_epoch"])
        best_model, history = st["best_model"], list(st["history"])
        elapsed_before, windows, resumed_from = float(st["elapsed"]), int(st["windows"]) + 1, int(st["epoch"])
        # The shuffle order is torch's global generator — DataLoader(shuffle=True) draws its
        # permutation from it — so restoring that stream is what makes epoch n+1 after a
        # resume the epoch it would have been without one.
        torch.set_rng_state(st["torch_rng"].cpu())
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        set_numpy_rng_state(st["numpy_rng"])
        print(f"resumed after epoch {resumed_from}, best {best:.4f} at epoch {best_epoch} "
              f"({elapsed_before:.0f}s of training already done)", flush=True)

    started = time.time()
    for epoch in range(first_epoch, args.epochs + 1):
        # relative_k_mode=0: double each epoch until the base value is reached (main.py:203)
        relative_k = min(args.relative_k * (2 ** (epoch - 1)) / (2 ** args.warm_up_epochs),
                         args.relative_k)
        tr = run_epoch(model, train_dl, device, optimiser, relative_k, args.freeze_encoder)
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_r": tr["r"],
               "val_loss": "", "val_r": "",
               "train_rmse": tr["rmse"], "train_contact": tr["contact"],
               "relative_k": relative_k, "val_rmse": ""}
        line = (f"epoch {epoch:4d}  k {relative_k:.2e}  train affinity mse {tr['loss']:7.4f}  "
                f"contact {tr['contact']:7.4f}  R {tr['r']:+.3f}")
        if val_dl:
            va = run_epoch(model, val_dl, device, None, relative_k, args.freeze_encoder)
            row.update(val_loss=va["loss"], val_r=va["r"], val_rmse=va["rmse"])
            line += f"  |  val mse {va['loss']:7.4f}  R {va['r']:+.3f}"
            score = va["loss"]
        else:
            score = tr["loss"]
        history.append(row)
        print(line, flush=True)

        if score < best:
            best, best_epoch = score, epoch
            # a plain state dict, so it reloads under weights_only=True — which is also what
            # embed_complexes.py expects
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_model, model_path)

        write_history(out_dir, history)
        if args.state:
            # written whole and renamed, because the window can end during the write
            tmp = args.state + ".tmp"
            torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                        "epoch": epoch, "best": best, "best_epoch": best_epoch,
                        "best_model": best_model, "history": history,
                        "elapsed": elapsed_before + time.time() - started,
                        "windows": windows,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": (torch.cuda.get_rng_state()
                                     if torch.cuda.is_available() else None),
                        "numpy_rng": numpy_rng_state()}, tmp)
            os.replace(tmp, args.state)

        if args.max_minutes is not None and time.time() - started >= args.max_minutes * 60:
            print(f"time budget reached after epoch {epoch}; resume with the same --state",
                  flush=True)
            break

    # A later window that never beats an earlier one would otherwise leave model.pt holding
    # whatever the last window happened to write.
    if best_model is not None and not model_path.exists():
        torch.save(best_model, model_path)
    write_history(out_dir, history)
    (out_dir / "summary.json").write_text(json.dumps({
        "model": "tankbind",
        "objectives": "interaction distance map + affinity, the authors' two losses",
        "affinity_loss_mode": "0; their default 1 penalises decoy pockets asymmetrically and "
                              "reduces to MSE when every pocket is native, which it is here",
        "pockets": "native only — p2rank is not run, the pocket is the ligand centroid",
        "epochs": len(history), "best_epoch": best_epoch, "best_score": best,
        "epochs_requested": args.epochs,
        "finished": len(history) >= args.epochs,
        "state_file": args.state, "max_minutes": args.max_minutes,
        "compute_windows": windows if args.state else 1,
        "resumed_after_epoch": resumed_from,
        "selected_on": "val_affinity_mse" if val_dl else "train_affinity_mse",
        "train_complexes": len(train_ds), "val_complexes": len(val_ds) if val_ds else 0,
        "train_dropped": len(train_dropped), "val_dropped": len(val_dropped),
        "dropped": {"train": train_dropped, "val": val_dropped},
        "training_ligand_conformer": "crystal",
        "validation_ligand_conformer": "rdkit" if val_dl else None,
        "validation_conformer_seed": args.conformer_seed if val_dl else None,
        "validation_objective": "affinity MSE only; no RDKit distance target",
        "validation_batch_size": 1,
        "cache_protocol_version": 2,
        "seed": args.seed, "freeze_encoder": args.freeze_encoder,
        "lr": args.lr, "batch_size": args.batch_size,
        "relative_k": args.relative_k, "warm_up_epochs": args.warm_up_epochs,
        # every window's training time, not only this one's
        "seconds": round(elapsed_before + time.time() - started, 1),
        "seconds_this_window": round(time.time() - started, 1),
        **provenance,
    }, indent=2) + "\n")

    print(f"\nbest {best:.4f} at epoch {best_epoch} -> {model_path}  "
          f"({time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
