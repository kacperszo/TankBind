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
        # Nearest-position matching is a bijection unless two atoms occupy the same point, and
        # ETKDG does produce such conformers: 5jm4's has two carbons at 0.000000 A apart,
        # measured 2026-12-02. That is a degenerate input rather than an order disagreement,
        # so it is reported by its own name.
        duplicates = len(owners) - len(set(owners))
        raise ValueError(f"{duplicates} coordinates do not identify a unique atom — two or more "
                         f"atoms occupy the same position, so this conformer is degenerate")
    return [mol.GetAtomWithIdx(i) for i in owners]


def check_one(mol, label: str) -> list[str]:
    """Return a list of complaints; empty means the two orderings agree."""
    problems = []
    coords, node_f, edge_list, _edge_f, _pair = extract_torchdrug_feature_from_mol(
        mol, has_LAS_mask=True)
    node_f = node_f.numpy()
    n = mol.GetNumAtoms()

    # Renumbering is NOT idempotent in general, and requiring that it be was wrong. Canonical
    # ranking breaks ties between symmetry-equivalent atoms arbitrarily, so a molecule with a
    # graph automorphism lands on an automorphic image instead of the identity and oscillates
    # rather than converging — 54 of the 16,379 PDBbind training ligands, benzene among them.
    # What must hold is weaker and is what the featuriser now enforces: the permutation is a
    # symmetry of the bond graph, under which nothing this function can measure changes. The two
    # checks below are the ones that decide, and they read the geometry rather than the order.
    renumbered = canonicalise_atom_order(mol)
    order = smiles_atom_output_order(renumbered)
    if order != list(range(n)):
        position = [0] * n
        for emitted_at, atom in enumerate(order):
            position[atom] = emitted_at
        bonds_of = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
                    for b in renumbered.GetBonds()}
        if {frozenset(position[a] for a in bond) for bond in bonds_of} != bonds_of:
            problems.append(f"{label}: canonical order is unstable and the permutation is not a "
                            f"symmetry of the bond graph — _smilesAtomOutputOrder = {order}")

    try:
        atoms = owning_atoms(mol, coords)
    except ValueError as e:
        return problems + [f"{label}: {e}"]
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
    p.add_argument("--ids", help="check exactly these complexes (comma- or space-separated, or "
                                 "a path to a file of them) instead of the first --n. The point "
                                 "of naming them is to re-check a set that is interesting rather "
                                 "than a set that sorts early.")
    args = p.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    if args.ids:
        text = (open(args.ids).read() if os.path.exists(args.ids) else args.ids)
        ids = [t for t in text.replace(",", " ").split() if t]
    else:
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
        try:
            conformer = rdkit_conformer(crystal, cid, args.workdir, args.conformer_seed)
        except Exception as e:
            # ETKDG does not embed every ligand. That is a property of the molecule, not a
            # disagreement between two atom orders, so it must not abort the sweep.
            print(f"  skip  {cid} rdkit: no conformer ({type(e).__name__}: {e})")
            checked += 1
            problems = check_one(crystal, f"{cid} crystal")
            bad += bool(problems)
            for line in problems:
                print(f"  FAIL  {line}")
            continue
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
