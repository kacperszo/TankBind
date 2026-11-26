"""Check that a ligand's coordinates and its graph features describe the same atoms.

A plain script rather than pytest, so it runs inside the image where the model runs.

What it defends. `extract_torchdrug_feature_from_mol` joins two things that are numbered
independently: `coords`, taken from the molecule's conformer and therefore in the order its
sdf/mol2 file lists atoms, and `molecule_features(Chem.MolToSmiles(mol))`, which reparses the
canonical SMILES and therefore numbers atoms in *canonical* order. For a PDBbind crystal ligand
those orders almost never coincide. The only check the function used to carry was

    assert coords.shape[0] == compound_node_features.shape[0]

and a count cannot see a permutation. Shapes agree, nothing raises, every golden reproduces,
and the distance-map target is silently scrambled against the prediction that supervises it.

Two assertions here, and the second is the one that does not depend on knowing the feature
layout:

* every atom's element, degree and hydrogen count, decoded out of the node-feature one-hots,
  must match the atom at the same index of the molecule `coords` came from;
* every bond in `edge_list` must be a short distance in `coords`. A covalent bond between
  heavy atoms is under 2.5 A; a permutation turns most of them into arbitrary distances.

Both are checked on the crystal ligand and on the RDKit conformer, because both are real
input policies and they fail differently: before the fix the crystal path was permuted for
281 of 285 CASF-2016 core-set ligands and the RDKit path for 15 of them.

usage:
    python test_atom_order.py --complexes /data [--n 25]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tankbind"))

from feature_utils import (canonicalise_atom_order,  # noqa: E402
                           extract_torchdrug_feature_from_mol,
                           smiles_atom_output_order)

from embed_complexes import read_ligand, rdkit_conformer  # noqa: E402
from tankbind_features import (ATOM_VOCAB, DEGREE_VOCAB,  # noqa: E402
                               NUM_HS_VOCAB)

RDLogger.DisableLog("rdApp.*")

# node features are five one-hots concatenated, each one slot wider than its vocabulary
# because torchdrug's `onehot` is called with allow_unknown=True; see tankbind_features.py
ELEMENT_SLICE = slice(0, len(ATOM_VOCAB) + 1)
DEGREE_SLICE = slice(ELEMENT_SLICE.stop, ELEMENT_SLICE.stop + len(DEGREE_VOCAB) + 1)
NUM_HS_SLICE = slice(DEGREE_SLICE.stop, DEGREE_SLICE.stop + len(NUM_HS_VOCAB) + 1)

MAX_HEAVY_ATOM_BOND = 2.5   # angstrom; the longest ordinary C-I is ~2.14


def decode(node_feature: np.ndarray, block: slice, vocab: list):
    out = []
    for row in node_feature:
        k = int(np.argmax(row[block]))
        out.append(vocab[k] if k < len(vocab) else None)
    return out


def owning_atoms(mol, coords):
    """For each row of `coords`, the atom of `mol` that sits at that position.

    Nothing in the returned tuple says which atom order `coords` is in, so the test recovers
    it from the geometry: positions within a molecule are distinct, so a coordinate identifies
    its atom. This is what makes the element check below independent of whether the
    featuriser renumbered, which is the thing under test.
    """
    positions = mol.GetConformer().GetPositions()
    owners = []
    for row in coords:
        d = np.linalg.norm(positions - row, axis=1)
        owners.append(int(np.argmin(d)))
    if sorted(owners) != list(range(mol.GetNumAtoms())):
        raise ValueError("coordinates do not match the molecule they came from")
    return [mol.GetAtomWithIdx(i) for i in owners]


def check_one(mol, label: str) -> list[str]:
    """Return a list of complaints; empty means the two orderings agree."""
    problems = []
    coords, node_f, edge_list, _edge_f, _pair = extract_torchdrug_feature_from_mol(
        mol, has_LAS_mask=True)
    node_f = node_f.numpy()
    n = mol.GetNumAtoms()

    if smiles_atom_output_order(canonicalise_atom_order(mol)) != list(range(n)):
        problems.append(f"{label}: renumbering is not idempotent — canonical order is unstable")

    atoms = owning_atoms(mol, coords)
    for name, block, vocab, getter in (
            ("element", ELEMENT_SLICE, ATOM_VOCAB, lambda a: a.GetSymbol()),
            ("degree", DEGREE_SLICE, DEGREE_VOCAB, lambda a: a.GetDegree()),
            ("numHs", NUM_HS_SLICE, NUM_HS_VOCAB, lambda a: a.GetTotalNumHs())):
        decoded = decode(node_f, block, vocab)
        actual = [getter(a) for a in atoms]
        bad = [i for i in range(n) if decoded[i] is not None and decoded[i] != actual[i]]
        if bad:
            problems.append(
                f"{label}: {len(bad)}/{n} atoms disagree on {name} between the node features "
                f"and the atom whose coordinates sit at the same index, e.g. index {bad[0]}: "
                f"features say {decoded[bad[0]]!r}, coordinates belong to {actual[bad[0]]!r}")

    bonds = {(int(i), int(j)) for i, j, _ in edge_list.numpy()}
    lengths = [float(np.linalg.norm(coords[i] - coords[j])) for i, j in bonds]
    over = [d for d in lengths if d > MAX_HEAVY_ATOM_BOND]
    if over:
        problems.append(
            f"{label}: {len(over)}/{len(lengths)} graph bonds are longer than "
            f"{MAX_HEAVY_ATOM_BOND} A in `coords` (worst {max(lengths):.2f} A) — the bond list "
            f"and the coordinates are in different atom orders")
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--complexes", required=True)
    p.add_argument("--n", type=int, default=25, help="how many complexes to check")
    p.add_argument("--workdir", default="/tmp/tankbind-atom-order")
    p.add_argument("--conformer-seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    ids = sorted(d for d in os.listdir(args.complexes)
                 if os.path.isdir(os.path.join(args.complexes, d)))[:args.n]

    checked, bad = 0, 0
    for cid in ids:
        d = os.path.join(args.complexes, cid)
        try:
            crystal = read_ligand(d, cid)
        except Exception as e:
            print(f"  skip  {cid}: {type(e).__name__}: {e}")
            continue
        conformer = rdkit_conformer(crystal, cid, args.workdir, args.conformer_seed)
        for label, mol in ((f"{cid} crystal", crystal), (f"{cid} rdkit", conformer)):
            checked += 1
            problems = check_one(mol, label)
            bad += bool(problems)
            for line in problems:
                print(f"  FAIL  {line}")
            if not problems:
                print(f"  ok    {label}")

    print(f"\n{checked - bad} / {checked} ligand featurisations self-consistent")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
