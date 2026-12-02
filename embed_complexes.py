"""Extract complex embeddings from TankBind, with the affinity head removed.

TankBind never builds one fused protein-ligand graph. It keeps the two sides separate and
models the complex as their **interaction**: a tensor `z` of shape (batch, residues, atoms,
128), refined by five rounds of triangle attention. So "the complex embedding" is a choice,
and the analysis behind this one is in CLAUDE.md.

**We do not invent the pooling.** The published checkpoints use `readout_mode=2`, which is
`head -> pool` — per-pair energies summed to a scalar, leaving no vector. But the authors'
own `readout_mode == 1` branch (`model.py:119`) defines exactly the aggregation we want:

    valid_interaction_z = (z * z_mask).sum(axis=(1, 2)) / z_mask.sum(axis=(1, 2))

a masked mean over the interaction tensor, feeding a `linear_energy` of shape (1, 128). That
is the authors' formula from a sibling branch, not our construction, and 128 is their own
choice of width. This is still recorded as `defined` rather than `native`, because the trained
head does not use it — but it is the most defensible aggregation available.

**p2rank is not needed here.** It exists to find pockets when you do not know where they are.
Every evaluation complex ships a bound ligand, so the pocket centre is the ligand centroid and
the whole segmentation step falls away.

**The ligand is a fresh RDKit conformer, as in the authors' test protocol.** Featurising the
*crystal* ligand instead hands TankBind the bound pose's intra-ligand distance distribution, and
the authors never do that at test time:
`examples/testset_evaluation_cleaned.ipynb` (cell 3) takes the SMILES of the crystal ligand,
generates a fresh RDKit conformer, and featurises that — the crystal pose is seen only in
training. `--ligand-conformer rdkit` reproduces their protocol, with one addition: their
`generate_conformation` passes no seed to ETKDG, so their test features change between runs, and
here `--conformer-seed` fixes it. The pocket centre is the crystal ligand's centroid either way,
since p2rank is not used.

Measured on CASF-2016 on 2026-09-24, over three independent seeds (0, 2 and 3 — RDKit's seeds 0
and 1 produce byte-identical conformers): the affinity head scores **R 0.852 ± 0.0004** on RDKit
conformers against **0.821** on the crystal pose, and a ridge on the frozen embedding **0.783**
against **0.762**. The model does better on the input it was evaluated on, despite being told less.
This became the default then; `--ligand-conformer crystal` gives the earlier behaviour. Training
(`train_complexes.py`) featurises the crystal ligand, as the authors' training set does.

**`--predict` writes the affinity head's output too.** TankBind has one — `affinity_pred`, the
second return value of `forward` — and until a trainer existed there was nothing to do with it,
so this script ignored it. Now that `train_complexes.py` fits that head, a run has to be able to
score with what it produced, or training it is open-loop.

usage:
    python embed_complexes.py --complexes /data --model /ckpt/self_dock.pt \
        --out /outputs/embeddings.npz --workdir /outputs/work [--predict /outputs/predictions.csv]
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from rdkit import Chem, RDLogger
from torch_geometric.loader import DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tankbind"))

from data import TankBind_prediction  # noqa: E402
from feature_utils import (extract_torchdrug_feature_from_mol,  # noqa: E402
                           get_clean_res_list, get_protein_feature, write_with_new_coords)
from rdkit.Chem import AllChem  # noqa: E402
from model import get_model  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def read_ligand(complex_dir: str, cid: str):
    """PDBbind ships both; the sdf fails to sanitise for some complexes and the mol2 does not.

    Hydrogens come off because `extract_torchdrug_feature_from_mol` takes `coords` from this
    molecule and the node features from a reparse of its canonical SMILES, where hydrogens are
    implicit. A ligand read with explicit hydrogens therefore produces more coordinates than
    feature rows and trips that function's count assert with an empty message. Measured over
    the whole 16,379-complex PDBbind training split on 2026-12-02: exactly three ligands have
    explicit hydrogens here -- 1cps (18 -> 16), 1mmr (35 -> 33) and 4oho (33 -> 32) -- and all
    three are among the complexes that were failing. For the other 16,376 the call is a no-op,
    so this cannot move a number that already exists, including the CASF golden.
    """
    for name, reader in ((f"{cid}_ligand.mol2", Chem.MolFromMol2File),
                         (f"{cid}_ligand.sdf", None)):
        path = os.path.join(complex_dir, name)
        if not os.path.exists(path):
            continue
        mol = reader(path, sanitize=True) if reader else next(
            (m for m in Chem.SDMolSupplier(path, sanitize=True) if m is not None), None)
        if mol is not None:
            return Chem.RemoveHs(mol)
    raise ValueError("no readable ligand")


def rdkit_conformer(crystal, cid: str, workdir: str, seed: int):
    """The authors' test-time ligand: a fresh RDKit conformer from the crystal ligand's SMILES.

    `feature_utils.generate_sdf_from_smiles_using_rdkit` with `shift_dis=0`, as their
    testset_evaluation_cleaned.ipynb calls it, and then their `read_mol`'s steps on the result —
    the sdf round trip is theirs and is kept, because re-reading can perceive a molecule
    differently from the object that was written. The only change is `randomSeed`: their
    `generate_conformation` builds `ETKDGv2()` with none, so it is not reproducible.
    """
    smiles = Chem.MolToSmiles(crystal)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv2()
    params.randomSeed = seed
    try:
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500, confId=0)
    except Exception:
        mol.Compute2DCoords()
    mol = Chem.RemoveHs(mol)
    path = os.path.join(workdir, f"{cid}_ligand_from_rdkit.sdf")
    write_with_new_coords(mol, mol.GetConformer().GetPositions(), path)
    # feature_utils.read_mol's reading steps, without its first line: it opens with
    # Chem.WrapLogs(), which only redirects RDKit's warnings and no longer exists in the RDKit
    # this tier runs. What it does to the molecule is exactly this.
    reread = Chem.MolFromMolFile(path, sanitize=False)
    if reread is None:
        raise ValueError("the RDKit conformer could not be read back")
    Chem.SanitizeMol(reread)
    return Chem.RemoveHs(reread)


# RDKit 2023.09 added STEREOATROPCW and STEREOATROPCCW to BondStereo, taking the enum from
# six values to eight. torchdrug builds its stereo one-hot from that enum's length, so a newer
# RDKit silently widens every bond feature vector by two — 21 columns where these weights were
# trained on 19. The layout is bond type (4) + direction (7) + stereo (6 then, 8 now) +
# conjugated (1) + length (1), which puts the two new columns at indices 17 and 18.
#
# They describe atropisomerism, which none of these ligands has: across 2132 bonds in 40
# CASF-2016 complexes both columns are identically zero. Dropping them therefore restores the
# exact feature layout the weights were trained on rather than approximating it.
STEREO_ATROP_COLUMNS = (17, 18)
EXPECTED_EDGE_FEATURES = 19


def trim_bond_features(edge_feature: torch.Tensor) -> torch.Tensor:
    """Drop the atropisomer stereo columns a newer RDKit adds, if they are present."""
    if edge_feature.shape[1] == EXPECTED_EDGE_FEATURES:
        return edge_feature
    if edge_feature.shape[1] != EXPECTED_EDGE_FEATURES + len(STEREO_ATROP_COLUMNS):
        raise ValueError(
            f"bond features are {edge_feature.shape[1]}-dimensional; expected "
            f"{EXPECTED_EDGE_FEATURES} or {EXPECTED_EDGE_FEATURES + 2}. The RDKit stereo "
            f"vocabulary has changed again and the column layout must be rechecked."
        )
    extra = edge_feature[:, list(STEREO_ATROP_COLUMNS)]
    if extra.abs().sum() != 0:
        raise ValueError(
            "a ligand actually uses atropisomer stereo, so these columns carry information "
            "and cannot be dropped. This needs the weights retrained, not a workaround."
        )
    keep = [i for i in range(edge_feature.shape[1]) if i not in STEREO_ATROP_COLUMNS]
    return edge_feature[:, keep]


def resolve_device(requested: str) -> str:
    """Honour `--device`, or say why it cannot be honoured.

    This used to read `requested if torch.cuda.is_available() else "cpu"`, which turns a card
    that failed to appear into a silent CPU run — the same numbers, twenty times slower, and
    nothing in the output to say which processor produced them. A missing card is a fact about
    the host worth stopping for, not a fallback.
    """
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"--device {requested} was asked for and torch reports no CUDA device. "
            "Run with --device cpu if that is what you meant.")
    return requested


def pooled(z: torch.Tensor, z_mask: torch.Tensor) -> torch.Tensor:
    """The authors' readout_mode 1 aggregation, model.py:119."""
    masked = z * z_mask.unsqueeze(-1)
    return masked.sum(axis=(1, 2)) / z_mask.sum(axis=(1, 2)).unsqueeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed complexes with the head removed")
    parser.add_argument("--complexes", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--predict", default=None,
                        help="also write complex_id,y_pred here, from the affinity head")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ligand-conformer", choices=["crystal", "rdkit"], default="rdkit",
                        help="a fresh RDKit conformer, as the authors' test protocol does "
                             "(default), or the bound pose — see the module docstring")
    parser.add_argument("--conformer-seed", type=int, default=0,
                        help="ETKDG seed for --ligand-conformer rdkit")
    args = parser.parse_args()

    device = resolve_device(args.device)
    parser_pdb = PDBParser(QUIET=True)
    # Its own subdirectory: args.workdir is also TankBind_prediction's dataset root, and the
    # conformer files are written before that dataset exists.
    conformer_dir = os.path.join(args.workdir, "rdkit_ligands")
    if args.ligand_conformer == "rdkit":
        os.makedirs(conformer_dir, exist_ok=True)

    ids = sorted(d for d in os.listdir(args.complexes)
                 if os.path.isdir(os.path.join(args.complexes, d)))

    protein_dict, compound_dict, rows, failed = {}, {}, [], []
    for cid in tqdm(ids, desc="Featurising"):
        d = os.path.join(args.complexes, cid)
        try:
            structure = parser_pdb.get_structure(cid, os.path.join(d, f"{cid}_protein.pdb"))
            res_list = get_clean_res_list(structure.get_residues(), verbose=False, ensure_ca_exist=True)
            protein_dict[cid] = get_protein_feature(res_list)

            mol = read_ligand(d, cid)
            featurised = mol
            if args.ligand_conformer == "rdkit":
                featurised = rdkit_conformer(mol, cid, conformer_dir, args.conformer_seed)
            coords, node_f, edge_list, edge_f, pair_dis = extract_torchdrug_feature_from_mol(
                featurised, has_LAS_mask=True)
            compound_dict[cid] = (coords, node_f, edge_list,
                                  trim_bond_features(edge_f), pair_dis)

            # the pocket is known: it is where the bound ligand sits, so p2rank is unnecessary
            centre = mol.GetConformer().GetPositions().mean(axis=0)
            rows.append([cid, cid, f"{cid}_pocket", ",".join(f"{v:.3f}" for v in centre)])
        except Exception as e:
            failed.append(f"{cid}: {type(e).__name__}: {e}")

    if failed:
        print(f"\n{len(failed)} complexes could not be featurised:")
        for f in failed[:10]:
            print("  ", f)
    if not rows:
        raise SystemExit("nothing to embed")

    info = pd.DataFrame(rows, columns=["protein_name", "compound_name", "pocket_name", "pocket_com"])
    dataset = TankBind_prediction(args.workdir, data=info,
                                  protein_dict=protein_dict, compound_dict=compound_dict)

    # get_model logs its configuration, so it needs a real logger rather than None
    import logging as _logging
    model = get_model(0, _logging.getLogger("tankbind"), device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()

    # A hook on the transition module captures z after the last triangle round, which is
    # exactly what the readout would have consumed. Their forward() stays untouched, so the
    # same checkpoint keeps producing the same affinities.
    captured: list[torch.Tensor] = []
    handle = model.tranistion.register_forward_hook(lambda m, i, o: captured.append(o.detach()))

    loader = DataLoader(dataset, batch_size=1, shuffle=False, follow_batch=["x", "compound_pair"])
    ids_out, vectors, scores = [], [], []
    with torch.no_grad():
        for i, data in enumerate(tqdm(loader, desc="Embedding")):
            captured.clear()
            _y_pred, affinity_pred = model(data.to(device))
            z = captured[-1]  # last transition = last refinement round
            mask = torch.ones(z.shape[:3], device=z.device)
            vectors.append(pooled(z, mask).cpu().numpy())
            scores.extend(affinity_pred.reshape(-1).cpu().tolist())
            ids_out.append(info.iloc[i]["protein_name"])
    handle.remove()

    if args.predict:
        import csv

        os.makedirs(os.path.dirname(args.predict) or ".", exist_ok=True)
        with open(args.predict, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["complex_id", "y_pred"])
            writer.writerows(zip(ids_out, scores))
        print(f"{len(scores)} affinities -> {args.predict}")

    matrix = np.concatenate(vectors, axis=0)
    np.savez(args.out, ids=np.array(ids_out), vectors=matrix)
    print(f"\n{len(ids_out)} embeddings of dimension {matrix.shape[1]} -> {args.out}")


if __name__ == "__main__":
    main()
