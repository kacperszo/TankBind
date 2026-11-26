"""Featurise MD frames into sharded npz for TankBind pretraining.

TankBind has a pretext target no other model in this collection has. Its `forward` already
emits a predicted distance between every pocket residue and every ligand atom, and the authors'
own contact loss already scores it. On an MD frame that label is free, so the encoder can be
pretrained through the authors' head with nothing of ours between the loss and the
representation.

Two targets come out of one pass, separated exactly as a "describe the present" and a "predict
the future" arm should be:

  absolute  frame n's own distance map. This is the authors' training objective, so the model
            is already good at it; it is the structure-description control.
  forecast  the distance map at frame n+gap, between the same residues and the same atoms.
            Predicting where the complex is going, in the only space TankBind represents.

**The forecast target needs no superposition, and that is deliberate.** A distance map computed
entirely inside frame n+gap — that frame's pocket coordinates against that frame's ligand
coordinates — is invariant to the whole complex translating and tumbling between the two frames.
Mixing frame n's protein with frame n+gap's ligand would have required a Kabsch fit on the
pocket backbone and would have made the target depend on how well that fit happened to work.
What is required instead is that the two frames agree on *which* residues and *which* atoms, and
that is checked here rather than assumed.

A third target rides along for free, because it costs one lookup: the descriptor columns from
`descriptors.csv`, which are the same scalar pretext the other models' arms used.

Why this script exists at all rather than reusing the dataset class: `TankBindDataSet` is a PyG
`Dataset` that loads every protein graph into memory on construction, and the mean graph here is
hundreds of kilobytes, so 10^5 frames does not fit. It also recomputes `get_keepNode`, a
pure-Python loop over every residue, on every `__getitem__`; paying it once is the point of a
cache.

Sharded and resumable: shards already on disk are kept, and the metadata file that marks the
build complete is written last.

usage, inside the model's own image (rdkit, biopython and torch live there, not on the host):
    python prepare_md_frames.py --frames /data --descriptors /data/descriptors.csv \\
        --ids /splits/train.csv --out /cache/tankbind_md_train --gap 12 --stride 3 \\
        --subset 500 --workers 16
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import scipy.spatial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tankbind"))

#: the scalar columns the other models' arms used, so the scalar arm asks the same question of
#: another encoder. A `targets.txt` beside the descriptors overrides this.
TARGETS = (
    "heavy_atom_contacts_3_5", "heavy_atom_contacts_4_5",
    "hydrogen_bonds_prot_lig", "hydrophobic_contacts_4",
    "ligand_PMI1", "ligand_PMI2", "ligand_PMI3", "ligand_NPR1", "ligand_NPR2",
    "ligand_RadiusOfGyration", "ligand_InertialShapeFactor", "ligand_Eccentricity",
    "ligand_Asphericity", "ligand_SpherocityIndex", "ligand_PBF",
    "pocket_RadiusOfGyration",
)
#: the escape filter the other MD builders use: a ligand that has left the pocket is not a
#: frame of this complex any more
RMSD_CUTOFF = 8.0
FRAME_DIR = re.compile(r"^(?P<file>(?P<pdb>[0-9a-z]{4})_run_\d)_frame_(?P<n>\d{3})$")
#: the model's own constants, from `construct_data_from_graph_gvp`
POCKET_RADIUS = 20.0
INTERACTION_THRESHOLD = 10.0

#: what one frame contributes to a shard
PARTS = ("p_xyz", "p_seq", "p_node_s", "p_node_v", "p_edge_index", "p_edge_s", "p_edge_v",
         "c_xyz", "c_x", "c_edge_list", "c_edge_attr", "c_pair",
         "dis_map_later", "later_mask")


def read_descriptors(path: str) -> dict[tuple[str, int], dict[str, str]]:
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if float(r["ligand_rmsd_first"]) >= RMSD_CUTOFF:
                continue
            rows[(r["file"], int(r["frame"]))] = r
    return rows


def targets_of(descriptors: str) -> tuple[str, ...]:
    path = os.path.join(os.path.dirname(os.path.abspath(descriptors)), "targets.txt")
    if not os.path.exists(path):
        return TARGETS
    with open(path) as f:
        return tuple(line.strip() for line in f if line.strip())


def vector(row: dict[str, str], targets) -> np.ndarray:
    return np.array([float(row[c]) if row[c] not in ("", "nan") else np.nan for c in targets],
                    dtype=np.float32)


def worker_init() -> None:
    import torch
    torch.set_num_threads(1)


def protein_of(pdb_path: str):
    """The GVP tuple plus the residue list, which is what the two frames have to agree on."""
    from Bio.PDB import PDBParser
    from feature_utils import get_clean_res_list, get_protein_feature
    structure = PDBParser(QUIET=True).get_structure("x", pdb_path)
    res_list = get_clean_res_list(structure.get_residues(), verbose=False, ensure_ca_exist=True)
    res_list = [r for r in res_list if all(a in r for a in ("N", "CA", "C", "O"))]
    keys = [(r.full_id[2], r.full_id[3][1], r.full_id[3][2], r.resname) for r in res_list]
    return get_protein_feature(res_list), keys


def ligand_of(sdf_path: str):
    """The ligand in the single atom order the featuriser uses, with its canonical SMILES.

    The SMILES travels with it because it is the identity the two frames are compared on: the
    featuriser numbers atoms in canonical-SMILES order, so two frames agree on atom j exactly
    when they produce the same canonical SMILES.
    """
    from rdkit import Chem
    from feature_utils import (canonicalise_atom_order,
                               extract_torchdrug_feature_from_mol)
    from embed_complexes import trim_bond_features
    mol = next((m for m in Chem.SDMolSupplier(sdf_path, sanitize=True) if m is not None), None)
    if mol is None:
        raise ValueError("unreadable ligand")
    mol = Chem.RemoveHs(mol)
    mol = canonicalise_atom_order(mol)
    coords, node_f, edge_list, edge_f, pair = extract_torchdrug_feature_from_mol(
        mol, has_LAS_mask=True)
    return Chem.MolToSmiles(mol), coords, node_f, edge_list, trim_bond_features(edge_f), pair


def frame_features(task):
    """Everything one (frame n, frame n+gap) pair contributes, or (frame_id, None, reason)."""
    frames_root, frame_id, later_id, pocket_radius = task
    from utils import get_keepNode, get_protein_edge_features_and_index
    d_now = os.path.join(frames_root, frame_id)
    d_later = os.path.join(frames_root, later_id)
    try:
        smiles_now, coords, node_f, edge_list, edge_f, pair = ligand_of(
            os.path.join(d_now, f"{frame_id}_ligand.sdf"))
        smiles_later, coords_later, *_ = ligand_of(
            os.path.join(d_later, f"{later_id}_ligand.sdf"))
        # atom correspondence, checked rather than assumed: same molecule perceived the same
        # way means the canonical order is the same order, which is what lets frame n+gap's
        # coordinates be indexed by frame n's atom numbering
        if smiles_now != smiles_later:
            return frame_id, None, "the two frames give different canonical SMILES"
        if coords.shape != coords_later.shape:
            return frame_id, None, "ligand atom count differs between the frames"

        (xyz, seq, node_s, node_v, edge_index, edge_s, edge_v), keys = protein_of(
            os.path.join(d_now, f"{frame_id}_protein.pdb"))
        (xyz_later, *_), keys_later = protein_of(
            os.path.join(d_later, f"{later_id}_protein.pdb"))

        com = coords.mean(axis=0)
        keepNode = get_keepNode(com, xyz.numpy(), xyz.shape[0], pocket_radius,
                                False, True, None, None)
        if keepNode.sum() < 5:
            return frame_id, None, f"only {int(keepNode.sum())} residues within the pocket radius"
        p_edge_index, p_edge_s, p_edge_v = get_protein_edge_features_and_index(
            edge_index, edge_s, edge_v, keepNode)

        # **The residue set is not constant along a MISATO trajectory.** These frames are
        # pocket-truncated per frame, and which residues survive the truncation changes: on
        # 10gs_run_0, frame 000 keeps 106 residues and frame 012 keeps 112, differing by eight
        # residues in both directions. So the forecast target is defined on the residues the
        # two frames share, matched by (chain, number, insertion code, name) rather than by
        # position, and the rest is masked out of the loss. The *input* graph stays frame n's
        # full pocket either way, so the absolute and forecast arms see the same inputs.
        position = {k: i for i, k in enumerate(keys_later)}
        kept_keys = [k for k, keep in zip(keys, keepNode) if keep]
        later_index = np.array([position.get(k, -1) for k in kept_keys], dtype=np.int64)
        residue_mask = later_index >= 0
        if residue_mask.sum() < 5:
            return frame_id, None, (f"only {int(residue_mask.sum())} pocket residues survive "
                                    f"into frame n+gap")

        # the forecast target: frame n+gap's own distance map, over the shared residues and
        # frame n's atom numbering. Internal to one frame, so no superposition is involved.
        later = scipy.spatial.distance.cdist(
            xyz_later.numpy()[np.clip(later_index, 0, None)], coords_later)
        later[later > INTERACTION_THRESHOLD] = INTERACTION_THRESHOLD
        later[~residue_mask] = 0.0

        out = {
            "p_xyz": xyz[keepNode].numpy().astype(np.float32),
            "p_seq": seq[keepNode].numpy().astype(np.int64),
            "p_node_s": node_s[keepNode].numpy().astype(np.float32),
            "p_node_v": node_v[keepNode].numpy().astype(np.float32),
            "p_edge_index": p_edge_index.numpy().astype(np.int64),
            "p_edge_s": p_edge_s.numpy().astype(np.float32),
            "p_edge_v": p_edge_v.numpy().astype(np.float32),
            "c_xyz": np.asarray(coords, dtype=np.float32),
            "c_x": node_f.numpy().astype(np.float32),
            "c_edge_list": edge_list.numpy().astype(np.int64),
            "c_edge_attr": edge_f.numpy().astype(np.float32),
            "c_pair": pair.reshape(-1, 16).numpy().astype(np.float32),
            "dis_map_later": later.astype(np.float32).ravel(),
            "later_mask": np.repeat(residue_mask, coords.shape[0]),
        }
        return frame_id, out, (int(keepNode.sum()), int(coords.shape[0]),
                               int(residue_mask.sum()))
    except Exception as e:  # noqa: BLE001 — one bad frame must not end the run
        return frame_id, None, f"{type(e).__name__}: {e}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True)
    p.add_argument("--descriptors", required=True)
    p.add_argument("--ids", required=True, help="csv with a complex_id column")
    p.add_argument("--out", required=True, help="output prefix; shards are <out>_<k>.npz")
    p.add_argument("--gap", type=int, default=12, help="frames ahead; 12 = 1 ns in MISATO")
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--shard-size", dest="shard_size", type=int, default=250)
    p.add_argument("--pocket-radius", dest="pocket_radius", type=float, default=POCKET_RADIUS,
                   help="the model's own, from construct_data_from_graph_gvp")
    p.add_argument("--subset", type=int, default=0,
                   help="keep only the first N complexes, sorted; 0 means all")
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()

    with open(args.ids, newline="") as f:
        wanted = sorted({r["complex_id"].lower() for r in csv.DictReader(f)})
    if args.subset:
        wanted = wanted[:args.subset]
    wanted_set = set(wanted)
    desc = read_descriptors(args.descriptors)
    targets = targets_of(args.descriptors)
    missing = [c for c in targets if c not in next(iter(desc.values()))]
    if missing:
        raise SystemExit(f"{args.descriptors} lacks target columns {missing}")

    present = {}
    for name in os.listdir(args.frames):
        m = FRAME_DIR.match(name)
        if m and m["pdb"] in wanted_set:
            present[(m["file"], int(m["n"]))] = name
    pairs = sorted((present[(file, n)], present[(file, n + args.gap)], file, n)
                   for (file, n) in present
                   if n % args.stride == 0 and (file, n + args.gap) in present
                   and (file, n) in desc and (file, n + args.gap) in desc)
    complexes = sorted({f.split("_run_")[0] for _, _, f, _ in pairs})
    print(f"{len(wanted)} complexes wanted, {len(complexes)} with frames; "
          f"{len(pairs)} pairs at gap {args.gap}, stride {args.stride}", flush=True)
    if not pairs:
        raise SystemExit("no pairs — check that --frames and --descriptors come from the same run")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    tasks = [(args.frames, now, later, args.pocket_radius) for now, later, _, _ in pairs]
    lookup = {now: (file, n) for now, _, file, n in pairs}

    chunks = [tasks[i:i + args.shard_size] for i in range(0, len(tasks), args.shard_size)]
    pool = Pool(args.workers, initializer=worker_init) if args.workers else None
    written, failed, reused = 0, 0, 0
    reasons: dict[str, int] = {}
    for k, chunk in enumerate(chunks):
        path, empty = f"{args.out}_{k:04d}.npz", f"{args.out}_{k:04d}.empty"
        if os.path.exists(path):
            with np.load(path) as z:
                written += len(z["ids"])
                failed += len(chunk) - len(z["ids"])
            reused += 1
            continue
        if os.path.exists(empty):
            failed += len(chunk)
            reused += 1
            continue
        shard, ids, y_later, y_now, sizes = {}, [], [], [], []
        results = (pool.imap(frame_features, chunk, chunksize=2) if pool
                   else map(frame_features, chunk))
        for frame_id, out, info in results:
            if out is None:
                failed += 1
                reasons[str(info)[:90]] = reasons.get(str(info)[:90], 0) + 1
                continue
            file, n = lookup[frame_id]
            key = str(len(ids))
            for part in PARTS:
                shard[f"{key}/{part}"] = out[part]
            ids.append(frame_id)
            y_later.append(vector(desc[(file, n + args.gap)], targets))
            y_now.append(vector(desc[(file, n)], targets))
            sizes.append(info)
        if ids:
            tmp = f"{args.out}_{k:04d}.tmp.npz"
            np.savez(tmp, ids=np.array(ids), targets=np.stack(y_later),
                     current=np.stack(y_now), sizes=np.array(sizes, dtype=np.int32), **shard)
            os.replace(tmp, path)
            written += len(ids)
        else:
            open(empty, "w").close()
        print(f"  shard {k + 1}/{len(chunks)}: {written} frames so far, {failed} dropped",
              flush=True)
    if pool:
        pool.close()
    if reasons:
        print("dropped because: " + "; ".join(f"{v}x {k}" for k, v in
                                              sorted(reasons.items(), key=lambda x: -x[1])[:6]))

    with open(f"{args.out}_meta.json", "w") as f:
        json.dump({"targets": list(targets), "gap": args.gap, "stride": args.stride,
                   "frames": written, "failed": failed, "shards": len(chunks),
                   "reused_shards": reused, "complexes": complexes,
                   "rmsd_cutoff": RMSD_CUTOFF, "pocket_radius": args.pocket_radius,
                   "interaction_threshold": INTERACTION_THRESHOLD,
                   "featurisation": "tankbind", "subset": args.subset,
                   "forecast_target": "frame n+gap's own distance map over the residues the two "
                                      "frames share and frame n's atom numbering, masked where "
                                      "they do not; no superposition is involved"},
                  f, indent=2)
    print(f"{written} frames in {len(chunks)} shards, {failed} dropped -> {args.out}_*.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
