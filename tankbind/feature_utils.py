from Bio.PDB import PDBParser
import pandas as pd
import numpy as np
import os
import rdkit.Chem as Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from tqdm import tqdm
import glob
import torch
import torch.nn.functional as F
from io import StringIO
import sys
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.PDBIO import Select
import scipy
import scipy.spatial
import requests
from rdkit.Geometry import Point3D

from tankbind_features import molecule_features

def read_mol(sdf_fileName, mol2_fileName, verbose=False):
    Chem.WrapLogs()
    stderr = sys.stderr
    sio = sys.stderr = StringIO()
    mol = Chem.MolFromMolFile(sdf_fileName, sanitize=False)
    problem = False
    try:
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        sm = Chem.MolToSmiles(mol)
    except Exception as e:
        sm = str(e)
        problem = True
    if problem:
        mol = Chem.MolFromMol2File(mol2_fileName, sanitize=False)
        problem = False
        try:
            Chem.SanitizeMol(mol)
            mol = Chem.RemoveHs(mol)
            sm = Chem.MolToSmiles(mol)
            problem = False
        except Exception as e:
            sm = str(e)
            problem = True

    if verbose:
        print(sio.getvalue())
    sys.stderr = stderr
    return mol, problem


def smiles_atom_output_order(mol):
    """The atom order `Chem.MolToSmiles` just emitted, as a list of original atom indices.

    RDKit stashes it on the molecule as a computed property, and only after a SMILES has
    actually been written — so the `MolToSmiles` call below is not redundant.
    """
    Chem.MolToSmiles(mol)
    return list(mol.GetPropsAsDict(includePrivate=True,
                                   includeComputed=True)['_smilesAtomOutputOrder'])


def canonicalise_atom_order(mol):
    """Renumber `mol` into canonical-SMILES atom order, which is the order its features
    will be built in.

    This is the authors' `write_renumbered_sdf` step without the file round trip. Their
    `construction_PDBbind_training_and_test_dataset.ipynb` renumbers every training ligand
    into `renumber_atom_index_same_as_smiles/` (cells 11-13) *before* featurising it (cell 38);
    this fork called `extract_torchdrug_feature_from_mol` on the molecule as read instead, and
    that function takes coordinates from the molecule while taking node and bond features from
    a reparse of its canonical SMILES. See that function's docstring for what went wrong.
    """
    order = smiles_atom_output_order(mol)
    if order == list(range(mol.GetNumAtoms())):
        return mol
    return Chem.RenumberAtoms(mol, order)


def write_renumbered_sdf(toFile, sdf_fileName, mol2_fileName):
    # read in mol
    mol, _ = read_mol(sdf_fileName, mol2_fileName)
    # reorder the mol atom number as in smiles.
    mol = canonicalise_atom_order(mol)
    w = Chem.SDWriter(toFile)
    w.write(mol)
    w.close()

def get_canonical_smiles(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def generate_rdkit_conformation_v2(smiles, n_repeat=50):
    mol = Chem.MolFromSmiles(smiles)
    # mol = Chem.RemoveAllHs(mol)
    # mol = Chem.AddHs(mol)
    ps = AllChem.ETKDGv2()
    # rid = AllChem.EmbedMolecule(mol, ps)
    for repeat in range(n_repeat):
        rid = AllChem.EmbedMolecule(mol, ps)
        if rid == 0:
            break
    if rid == -1:
        print("rid", pdb, rid)
        ps.useRandomCoords = True
        rid = AllChem.EmbedMolecule(mol, ps)
        if rid == -1:
            mol.Compute2DCoords()
        else:
            AllChem.MMFFOptimizeMolecule(mol, confId=0)
    else:
        AllChem.MMFFOptimizeMolecule(mol, confId=0)
    # mol = Chem.RemoveAllHs(mol)
    return mol


def binarize(x):
    return torch.where(x > 0, torch.ones_like(x), torch.zeros_like(x))

#adj - > n_hops connections adj
def n_hops_adj(adj, n_hops):
    adj_mats = [torch.eye(adj.size(0), dtype=torch.long, device=adj.device), binarize(adj + torch.eye(adj.size(0), dtype=torch.long, device=adj.device))]

    for i in range(2, n_hops+1):
        adj_mats.append(binarize(adj_mats[i-1] @ adj_mats[1]))
    extend_mat = torch.zeros_like(adj)

    for i in range(1, n_hops+1):
        extend_mat += (adj_mats[i] - adj_mats[i-1]) * i

    return extend_mat

def get_LAS_distance_constraint_mask(mol):
    # Get the adj
    adj = Chem.GetAdjacencyMatrix(mol)
    adj = torch.from_numpy(adj)
    extend_adj = n_hops_adj(adj,2)
    # add ring
    ssr = Chem.GetSymmSSSR(mol)
    for ring in ssr:
        # print(ring)
        for i in ring:
            for j in ring:
                if i==j:
                    continue
                else:
                    extend_adj[i][j]+=1
    # turn to mask
    mol_mask = binarize(extend_adj)
    return mol_mask

def Seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def get_compound_pair_dis_distribution(coords, LAS_distance_constraint_mask=None):
    pair_dis = scipy.spatial.distance.cdist(coords, coords)
    bin_size=1
    bin_min=-0.5
    bin_max=15
    if LAS_distance_constraint_mask is not None:
        pair_dis[LAS_distance_constraint_mask==0] = bin_max
        # diagonal is zero.
        for i in range(pair_dis.shape[0]):
            pair_dis[i, i] = 0
    pair_dis = torch.tensor(pair_dis, dtype=torch.float)
    pair_dis[pair_dis>bin_max] = bin_max
    pair_dis_bin_index = torch.div(pair_dis - bin_min, bin_size, rounding_mode='floor').long()
    pair_dis_one_hot = torch.nn.functional.one_hot(pair_dis_bin_index, num_classes=16)
    pair_dis_distribution = pair_dis_one_hot.float()
    return pair_dis_distribution


def extract_torchdrug_feature_from_mol(mol, has_LAS_mask=False):
    """Coordinates and graph features for one ligand, in **one** atom order.

    The atom order is the trap. `coords` comes from the molecule's conformer, i.e. the order
    the sdf/mol2 file lists atoms in, while `molecule_features(Chem.MolToSmiles(mol))`
    reparses the canonical SMILES and therefore numbers atoms in *canonical* order. For a
    PDBbind crystal ligand those two orders almost never coincide — 281 of the 285 CASF-2016
    core-set ligands are permuted — so row j of `coords` and row j of `compound_node_features`
    described different atoms. Nothing raised: the shapes agree, the assert below only counts.

    Downstream, `construct_data_from_graph_gvp` builds `dis_map` from `coords` while the
    model's interaction tensor `z` is indexed along its ligand axis by the GIN's node order,
    which is the feature order. So the training distance target was permuted against the
    prediction it supervises, and `compound_pair` — built here from `coords` — was permuted
    against the ligand nodes it conditions.

    Measured with the authors' own `self_dock.pt` over 30 PDBbind complexes: mean contact MSE
    0.5953 as the fork featurised them against 0.1276 with the molecule renumbered first,
    lower on 28 of 30, and affinity predictions moving 0.65 pK on average.

    The fix is the authors' own: they renumber every ligand to canonical-SMILES order before
    featurising it. Doing it here rather than in the callers means the two orders cannot drift
    apart again, whichever molecule arrives.
    """
    mol = canonicalise_atom_order(mol)
    coords = mol.GetConformer().GetPositions()
    if has_LAS_mask:
        LAS_distance_constraint_mask = get_LAS_distance_constraint_mask(mol)
    else:
        LAS_distance_constraint_mask = None
    pair_dis_distribution = get_compound_pair_dis_distribution(coords, LAS_distance_constraint_mask=LAS_distance_constraint_mask)
    # torchdrug replaced by tankbind_features, which reimplements its two feature functions
    # in plain RDKit. Verified array-for-array against torchdrug 0.1.2 on 30 core-set
    # complexes (`compare_featurizer.py`), because a silently reordered column here would
    # still produce the right shapes and plausible-looking embeddings.
    node_feature, edge_list_np, edge_weight_np, edge_feature_np = molecule_features(
        Chem.MolToSmiles(mol))
    compound_node_features = torch.from_numpy(node_feature)
    edge_list = torch.from_numpy(edge_list_np)
    edge_weight = torch.from_numpy(edge_weight_np)
    assert edge_weight.max() == 1
    assert edge_weight.min() == 1
    # An empty AssertionError cost an hour of diagnosis on 2026-12-02; say what it means.
    # The usual cause is a molecule carrying explicit hydrogens, which the canonical
    # SMILES this reparses drops. `read_ligand` strips them for that reason.
    assert coords.shape[0] == compound_node_features.shape[0], (
        f"{coords.shape[0]} coordinates but {compound_node_features.shape[0]} feature "
        f"rows: the molecule and its canonical SMILES disagree on how many atoms it has, "
        f"usually because it carries explicit hydrogens")
    # A count cannot see a permutation, so check the orders themselves: after the renumber
    # above, writing the canonical SMILES must emit the atoms in the order they are stored in --
    # OR emit them in an order that no feature in this function can tell apart from that one.
    #
    # The second case is not a loophole, it is most of symmetric chemistry. Canonical ranking
    # breaks ties between symmetry-equivalent atoms arbitrarily, so for a molecule with a graph
    # automorphism the renumber lands on *an* automorphic image rather than on the identity, and
    # renumbering again does not converge -- it oscillates. 1l83 is benzene in T4 lysozyme and
    # comes back as [2, 1, 0, 5, 4, 3], a reflection of the hexagon. Requiring the identity
    # rejected 54 of the 16,379 PDBbind training complexes on 2026-12-02, every one of them
    # harmlessly: measured, all 54 were bond-preserving, feature-preserving permutations.
    #
    # Under such a permutation sigma: node features are constant on each symmetry class, so row
    # i's contents are atom i's contents whichever image was emitted; the edge list is
    # sigma^-1(bonds) = bonds; and `coords`, `pair_dis` and the LAS mask are read off `mol`
    # directly and never permuted at all. So check the invariant rather than the symptom.
    order = smiles_atom_output_order(mol)
    if order != list(range(mol.GetNumAtoms())):
        position = [0] * mol.GetNumAtoms()
        for emitted_at, atom in enumerate(order):
            position[atom] = emitted_at
        bonds = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}
        restored = np.empty_like(node_feature)
        restored[np.asarray(order)] = node_feature
        if {frozenset(position[a] for a in bond) for bond in bonds} != bonds:
            raise ValueError(
                "ligand atom order is not canonical after renumbering and the permutation is "
                "not a graph automorphism, so `coords` and the node features describe different "
                f"atoms: _smilesAtomOutputOrder = {order}")
        if not np.array_equal(restored, node_feature):
            raise ValueError(
                "ligand atom order is not canonical after renumbering and the node features are "
                "not invariant under the permutation, so `coords` and the node features describe "
                f"different atoms: _smilesAtomOutputOrder = {order}")
    edge_feature = torch.from_numpy(edge_feature_np)
    x = (coords, compound_node_features, edge_list, edge_feature, pair_dis_distribution)
    return x

import gvp
import gvp.data

three_to_one = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 
                'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 
                'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}

def get_clean_res_list(res_list, verbose=False, ensure_ca_exist=False, bfactor_cutoff=None):
    clean_res_list = []
    for res in res_list:
        hetero, resid, insertion = res.full_id[-1]
        if hetero == ' ':
            if res.resname not in three_to_one:
                if verbose:
                    print(res, "has non-standard resname")
                continue
            if (not ensure_ca_exist) or ('CA' in res):
                if bfactor_cutoff is not None:
                    ca_bfactor = float(res['CA'].bfactor)
                    if ca_bfactor < bfactor_cutoff:
                        continue
                clean_res_list.append(res)
        else:
            if verbose:
                print(res, res.full_id, "is hetero")
    return clean_res_list


def get_protein_feature(res_list):
    # protein feature extraction code from https://github.com/drorlab/gvp-pytorch
    # ensure all res contains N, CA, C and O
    res_list = [res for res in res_list if (('N' in res) and ('CA' in res) and ('C' in res) and ('O' in res))]
    # construct the input for ProteinGraphDataset
    # which requires name, seq, and a list of shape N * 4 * 3
    structure = {}
    structure['name'] = "placeholder"
    structure['seq'] = "".join([three_to_one.get(res.resname) for res in res_list])
    coords = []
    for res in res_list:
        res_coords = []
        for atom in [res['N'], res['CA'], res['C'], res['O']]:
            res_coords.append(list(atom.coord))
        coords.append(res_coords)
    structure['coords'] = coords
    torch.set_num_threads(1)        # this reduce the overhead, and speed up the process for me.
    dataset = gvp.data.ProteinGraphDataset([structure])
    protein = dataset[0]
    x = (protein.x, protein.seq, protein.node_s, protein.node_v, protein.edge_index, protein.edge_s, protein.edge_v)
    return x

# Seed_everything(seed=42)

# used for testing.
def remove_hetero_and_extract_ligand(res_list, verbose=False, ensure_ca_exist=False, bfactor_cutoff=None):
    # get all regular protein residues. and ligand.
    clean_res_list = []
    ligand_list = []
    for res in res_list:
        hetero, resid, insertion = res.full_id[-1]
        if hetero == ' ':
            if (not ensure_ca_exist) or ('CA' in res):
                # in rare case, CA is not exists.
                if bfactor_cutoff is not None:
                    ca_bfactor = float(res['CA'].bfactor)
                    if ca_bfactor < bfactor_cutoff:
                        continue
                clean_res_list.append(res)
        elif hetero == 'W':
            # is water, skipped.
            continue
        else:
            ligand_list.append(res)
            if verbose:
                print(res, res.full_id, "is hetero")
    return clean_res_list, ligand_list

def get_res_unique_id(residue):
    pdb, _, chain, (_, resid, insertion) = residue.full_id
    unique_id = f"{chain}_{resid}_{insertion}"
    return unique_id

def save_cleaned_protein(c, proteinFile):
    res_list = list(c.get_residues())
    clean_res_list, ligand_list = remove_hetero_and_extract_ligand(res_list)
    res_id_list = set([get_res_unique_id(residue) for residue in clean_res_list])

    io=PDBIO()
    class MySelect(Select):
        def accept_residue(self, residue, res_id_list=res_id_list):
            if get_res_unique_id(residue) in res_id_list:
                return True
            else:
                return False
    io.set_structure(c)
    io.save(proteinFile, MySelect())
    return clean_res_list, ligand_list

def split_protein_and_ligand(c, pdb, ligand_seq_id, proteinFile, ligandFile):
    clean_res_list, ligand_list = save_cleaned_protein(c, proteinFile)
    chain = c.id
    # should take a look of this ligand_list to ensure we choose the right ligand.
    seq_id = ligand_seq_id
    # download the ligand in sdf format from rcsb.org. because we pdb format doesn't contain bond information.
    # you could also use openbabel to do this.
    url = f"https://models.rcsb.org/v1/{pdb}/ligand?auth_asym_id={chain}&auth_seq_id={seq_id}&encoding=sdf&filename=ligand.sdf"
    r = requests.get(url)
    open(ligandFile , 'wb').write(r.content)
    return clean_res_list, ligand_list

def generate_conformation(mol):
    mol = Chem.AddHs(mol)
    ps = AllChem.ETKDGv2()
    try:
        rid = AllChem.EmbedMolecule(mol, ps)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500, confId=0)
    except:
        mol.Compute2DCoords()
    mol = Chem.RemoveHs(mol)
    return mol

def write_with_new_coords(mol, new_coords, toFile):
    # put this new coordinates into the sdf file.
    w = Chem.SDWriter(toFile)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        x,y,z = new_coords[i]
        conf.SetAtomPosition(i,Point3D(x,y,z))
    # w.SetKekulize(False)
    w.write(mol)
    w.close()

def generate_sdf_from_smiles_using_rdkit(smiles, rdkitMolFile, shift_dis=30, fast_generation=False):
    mol_from_rdkit = Chem.MolFromSmiles(smiles)
    if fast_generation:
        # conformation generated using Compute2DCoords is very fast, but less accurate.
        mol_from_rdkit.Compute2DCoords()
    else:
        mol_from_rdkit = generate_conformation(mol_from_rdkit)
    coords = mol_from_rdkit.GetConformer().GetPositions()
    new_coords = coords + np.array([shift_dis, shift_dis, shift_dis])
    write_with_new_coords(mol_from_rdkit, new_coords, rdkitMolFile)

def select_chain_within_cutoff_to_ligand_v2(x):
    # pdbFile = f"/pdbbind2020/pdbbind_files/{pdb}/{pdb}_protein.pdb"
    # ligandFile = f"/pdbbind2020/renumber_atom_index_same_as_smiles/{pdb}.sdf"
    # toFile = f"{toFolder}/{pdb}_protein.pdb"
    # cutoff = 10
    pdbFile, ligandFile, cutoff, toFile = x
    
    parser = PDBParser(QUIET=True)
    s = parser.get_structure("x", pdbFile)
    all_res = get_clean_res_list(s.get_residues(), verbose=False, ensure_ca_exist=True)
    all_atoms = [atom for res in all_res for atom in res.get_atoms()]
    protein_coords = np.array([atom.coord for atom in all_atoms])
    chains = np.array([atom.full_id[2] for atom in all_atoms])

    mol = Chem.MolFromMolFile(ligandFile)
    lig_coords = mol.GetConformer().GetPositions()

    protein_atom_to_lig_atom_dis = scipy.spatial.distance.cdist(protein_coords, lig_coords)

    is_in_contact = (protein_atom_to_lig_atom_dis < cutoff).max(axis=1)
    chains_in_contact = set(chains[is_in_contact])
    
    # save protein chains that belong to chains_in_contact
    class MySelect(Select):
        def accept_residue(self, residue, chains_in_contact=chains_in_contact):
            pdb, _, chain, (_, resid, insertion) = residue.full_id
            if chain in chains_in_contact:
                return True
            else:
                return False

    io=PDBIO()
    io.set_structure(s)
    io.save(toFile, MySelect())