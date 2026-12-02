# TankBind — a complex modelled as an interaction, not a fused graph

## Upstream

A fork of the authors' TankBind repository (Wei Lu et al., Galixir Technologies; MIT licence, see
[LICENSE](LICENSE)), the code for the NeurIPS 2022 paper
[TANKBind: Trigonometry-Aware Neural NetworKs for Drug-Protein Binding Structure Prediction](https://biorxiv.org/cgi/content/short/2022.06.06.495043v1).
Commits up to `ff85f51` are the authors'; everything after is this fork's. The authors' README is
kept verbatim as [README.upstream.md](README.upstream.md); **its build and run instructions are not
current for this fork.** The published checkpoints are in `saved_models/`, as in the authors'
repository.

## What it is

The two sides stay separate and the complex is their **interaction**: a tensor of
shape (residues, atoms, 128) refined by five rounds of triangle attention. Protein features come from
GVP local frames, the ligand carries a pair-distance matrix. Two heads read the refined tensor — a
distance map and an affinity — so the trained model holds no complex vector, and the embedding uses
the authors' own `readout_mode == 1` formula, a masked mean.

Two images are built here. The reference one (`Containerfile`) is the original environment
(torch 1.13, python 3.8, torchdrug). The clean one (`Containerfile.gpu`) removes torchdrug and every
compiled PyG extension and runs torch 2.5.1.

## State

| | |
|---|---|
| CASF-2016 scoring | **R 0.852**, RMSE 1.141, n=285 |
| CASF-2016 ranking | **rho 0.714** |
| embedding | 128d, the authors' formula, probe R 0.781 — 92% of its own head |
| agreement with stored reference embeddings | reference image 0.0; clean image 1.1e-02 embed (max abs difference), 0.0 predict, against a tolerance of 0.02 |
| ligand input | a fresh RDKit conformer, as in the authors' test protocol; the crystal pose gave R 0.821 |
| invariance | rotation and translation, to 1.6e-05 |

**The affinity is scored against a native pocket** — the ligand centroid, no p2rank — which is an
easier question than the published protocol asks.

## Build

```bash
podman build --format=docker -t tankbind:latest .                              # reference: torchdrug, py3.8
podman build --format=docker -f Containerfile.gpu -t tankbind-torch:latest .   # clean stack
```

## Run it

Every command below runs with `--network=none` and a read-only root filesystem. The weights
(`saved_models/self_dock.pt`) are in this repository. `finetune` additionally needs an
encoder-only file (the checkpoint with the two head prefixes listed in `transfer.py` removed).

Input is one directory per complex:

    <complexes>/<id>/<id>_protein.pdb
    <complexes>/<id>/<id>_ligand.sdf      # or .mol2; several models try both

**p2rank is not needed.** It exists to find pockets when you do not know where they are; every evaluation complex ships a bound ligand, so the pocket centre is the ligand centroid and the segmentation step falls away. Point this at apo structures and you will need p2rank back.

```bash
# reference image — localhost/tankbind:latest

# embed
podman run --rm \
    --network=none --read-only \
    --tmpfs /tmp:rw,size=2g \
    -v /path/to/complexes:/data:ro \
    -v /path/to/outputs:/outputs:rw,U \
    -v "$PWD/saved_models:/ckpt:ro" \
    localhost/tankbind:latest \
    sh -c 'cd /tmp && python /work/embed_complexes.py --complexes /data --model /ckpt/self_dock.pt --out /outputs/embeddings.npz --workdir /outputs/work --device cpu'
```

```bash
# clean image — localhost/tankbind-torch:latest

# predict
podman run --rm \
    --network=none --read-only \
    --tmpfs /tmp:rw,size=2g \
    -v /path/to/complexes:/data:ro \
    -v /path/to/outputs:/outputs:rw,U \
    -v "$PWD/saved_models:/ckpt:ro" \
    localhost/tankbind-torch:latest \
    sh -c 'cd /tmp && python /work/embed_complexes.py --complexes /data --model /ckpt/self_dock.pt --out /outputs/embeddings.npz --workdir /outputs/work --predict /outputs/predictions.csv --device cpu'

# embed
podman run --rm \
    --network=none --read-only \
    --tmpfs /tmp:rw,size=2g \
    -v /path/to/complexes:/data:ro \
    -v /path/to/outputs:/outputs:rw,U \
    -v "$PWD/saved_models:/ckpt:ro" \
    localhost/tankbind-torch:latest \
    sh -c 'cd /tmp && python /work/embed_complexes.py --complexes /data --model /ckpt/self_dock.pt --out /outputs/embeddings.npz --workdir /outputs/work --device cpu'

# train
podman run --rm \
    --network=none --read-only \
    --tmpfs /tmp:rw,size=2g \
    -v /path/to/complexes:/data:ro \
    -v /path/to/outputs:/outputs:rw,U \
    -v "$PWD/saved_models:/ckpt:ro" \
    -v /path/to/splits:/splits:ro \
    -v /path/to/cache:/cache:rw,U \
    --shm-size 4g \
    localhost/tankbind-torch:latest \
    sh -c 'cd /tmp && python /work/train_complexes.py --complexes /data --labels /splits/train.csv --out /outputs --seed 0 --device cpu --val-labels /splits/val.csv --cache /cache --epochs 30'

# finetune  (encoder frozen; drop --freeze-encoder to tune all of it)
podman run --rm \
    --network=none --read-only \
    --tmpfs /tmp:rw,size=2g \
    -v /path/to/complexes:/data:ro \
    -v /path/to/outputs:/outputs:rw,U \
    -v "$PWD/saved_models:/ckpt:ro" \
    -v /path/to/splits:/splits:ro \
    -v /path/to/cache:/cache:rw,U \
    --shm-size 4g \
    localhost/tankbind-torch:latest \
    sh -c 'cd /tmp && python /work/train_complexes.py --complexes /data --labels /splits/train.csv --out /outputs --seed 0 --device cpu --val-labels /splits/val.csv --cache /cache --epochs 30 --init-encoder /ckpt/encoder.pt --freeze-encoder'
```

## What comes out

| file | holds |
|---|---|
| `embeddings.npz` | `ids` and `vectors`, 128-dim — a masked mean over the interaction tensor, the authors' own `readout_mode == 1` formula |
| `predictions.csv` | `complex_id,y_pred` from the affinity head, with `--predict` |
| `work/` | the processed dataset PyG caches; reuse it between runs |

## Before you trust the numbers

**The clean tier is not bit-identical to the reference one, and the difference is measured.** `torch_cluster`'s `knn_graph` returns each node's neighbours in neither distance nor index order — a heap artefact with no rule to reproduce — so `tankbind/torch_ops.py` returns a canonical order instead and prefers the extension wherever it is installed. `compare_knn_graph.py` shows the edge *set* is identical on every backbone tested; only a handful of rows are ordered differently. Five rounds of triangle attention turn that into a median embedding difference of 4.5e-08 and a maximum of 1.1e-02, with CASF Pearson R unchanged to six decimal places.

Affinity comes from a native pocket here, which is an easier question than the published protocol asks.

## Training and validation

`train_complexes.py` trains the model on the authors' two objectives (contact distance map and
affinity) or fine-tunes it from a transferred encoder. Choices that differ from the authors' own
`main.py`, and why:

- **Validation uses a fresh RDKit conformer** (seed 0, independent of the training seed), the
  crystal pocket centre rounded to three decimals, batch size 1, and scores affinity MSE only.
  This makes checkpoint selection match what `embed_complexes.py` does at inference. It is a
  different protocol from the authors' crystal-ligand validation, not a defect in theirs.
- **Training still uses crystal ligands** and the original contact-plus-affinity objectives and
  warm-up. Crystal coordinates supply the distance targets: RDKit coordinates do not define a valid
  native distance target and can reorder atoms through SMILES, so RDKit distance maps are never
  treated as supervision.
- **Feature caches are keyed by content**: labels, input-file contents, conformer policy and seed.
  A split filename alone is not enough to identify a cached graph; the `v2` namespace is separate
  and older caches are never overwritten.
- **Failures raise instead of shrinking the split**: invalid or duplicate labels, preprocessing
  failures, non-finite objectives or gradients, and an empty validation set all stop the run.
- Native pockets remain privileged information; this is not p2rank or decoy-pocket training.

`test_training_contract.py` checks these properties inside the clean image.
`check_validation_parity.py` compares the validation inputs and MSE against a reloaded run of the
inference script on a two-complex fixture. They are plumbing checks, not performance measurements.

## Porting notes

**Where the embedding comes from.** TankBind keeps protein and ligand separate and models the
complex as their interaction: a tensor `z` of shape (batch, residues, atoms, 128), refined by five
rounds of triangle attention, so "the complex embedding" is a choice rather than a layer output. The
published checkpoints run `readout_mode=2`, which computes a per-pair energy and sums scalars and
leaves no vector to take. The authors' own `readout_mode == 1` branch (`model.py:119`) defines the
needed aggregation, a masked mean over the interaction tensor feeding a `linear_energy` of width 128:

```python
valid_interaction_z = (z * z_mask).sum(axis=(1, 2)) / z_mask.sum(axis=(1, 2))
```

It comes from a branch the released weights do not take, so the trained head does not use it, but it
is the authors' formula and not one invented here.

**RDKit widened the bond features, not torchdrug.** The forward first died on `mat1 and mat2 shapes
cannot be multiplied (26x21 and 19x56)`: ligand bond features were 21-dimensional where the
published weights expect 19. Node features matched exactly, so it was bonds alone:

    bond type (4) + direction (7) + stereo (6 -> 8) + conjugated (1) + length (1)

RDKit 2023.09 added `STEREOATROPCW` and `STEREOATROPCCW` to the `BondStereo` enum, taking it from six
values to eight, and torchdrug derives its stereo one-hot from that enum's length. A newer RDKit
therefore adds two columns at indices 17 and 18 without saying anything. Both are identically zero
across 2132 bonds in 40 CASF-2016 complexes (atropisomerism does not occur in these ligands), so
dropping them restores the exact layout the weights were trained on. `trim_bond_features` refuses to
drop them if a ligand ever does use that stereo, because then the columns carry information and the
answer is retraining. The git history rules out the obvious suspect: the weights were uploaded
2022-05-25 with `conda install torchdrug` unpinned and `df47d7f` pinned 0.1.2 two weeks later, so the
pin was never the problem; RDKit moved underneath both. The clean image therefore pins
`rdkit=2024.03.5` (21-dimensional bond features before trimming, 19 after).

**The clean stack and its tolerance.** `torch_scatter`, `torch_sparse` and `torch_cluster` each build
against one torch ABI, so the wheel index was the torch pin; PyG dropped the hard dependency in 2.4.
`tankbind/torch_ops.py` replaces the four functions actually used (`scatter_mean/add/max` in
`gvp/__init__.py`, `GATv2.py`, `GINv2.py`, and `knn_graph` in `gvp/data.py`) and prefers the extension
wherever it is installed, so the reference image stays bit-for-bit. `scatter` is bit-identical.
`knn_graph` is not: `torch_cluster` returns each node's neighbours in neither distance nor index
order, a heap artefact with no rule to reproduce, so `torch_ops` returns a canonical order. The edge
set is identical on every backbone tested (`compare_knn_graph.py`); only a few rows are ordered
differently, and five rounds of triangle attention turn that into a median embedding difference of
4.5e-08, a maximum of 1.1e-02, and a CASF Pearson R unchanged at 0.820826 (that figure is for the
crystal-ligand input; see State). `test_invariance.py` checks what the rewrite could have broken
beyond the stored reference: rotating and translating a complex leaves the embedding alone to 1.6e-05
on vectors of norm 25-35.

```bash
python test_invariance.py --complexes /data --model /ckpt/self_dock.pt --n 2 --trials 2
python compare_knn_graph.py --complexes /data --check knn_reference.npz
```

**Environment facts.**

- `mkl<2024` is pinned on purpose: MKL 2024.1+ removes the symbol `iJIT_NotifyEvent`, which breaks
  `import torch` outright.
- `freesasa`, `h5py` and `python-lmdb` must come from conda, not pip: the slim image has no
  compiler, so pip builds them from source and fails. `atom3d` pulls freesasa.
- `atom3d` is a real dependency the authors' README omits (`from atom3d.datasets import LMDBDataset`);
  it installs via pip. The README lists `mlcrate` and `pyarrow`, which the code never imports.
- PyTorch resolves to 1.13.1 in the reference image, not the README's 1.12; the solver bumps it and
  the PyG builds are for 1.13.
- torchdrug compiles C++ extensions on import and creates its lock file at a relative path, so a
  read-only working directory fails before any model code runs. Run from a writable cwd (the
  commands above `cd /tmp`).
- `get_model` needs a real logger, not `None`; it logs its configuration on construction.
- micromamba images require `podman build --format=docker`, and `ARG MAMBA_DOCKERFILE_ACTIVATE=1`
  must precede any `RUN` that needs python.
- Weights load through `torch.load`, which is pickle and so code execution on deserialisation. The
  checkpoints here scan clean (only a plain state dict), but run them network-off regardless.
## One atom order, and the bug that came of having two

`extract_torchdrug_feature_from_mol` joins two things that were numbered independently.
`coords` came from the molecule's conformer — the order its sdf or mol2 file lists atoms in —
while the node and bond features came from `molecule_features(Chem.MolToSmiles(mol))`, which
reparses the canonical SMILES and therefore numbers atoms in *canonical* order. The only
consistency check was

```python
assert coords.shape[0] == compound_node_features.shape[0]
```

and a count cannot see a permutation. The authors knew: their
`construction_PDBbind_training_and_test_dataset.ipynb` renumbers every training ligand into a
directory called `renumber_atom_index_same_as_smiles` (cells 11-13) and featurises from *that*
(cell 38). `write_renumbered_sdf` survived into this fork with no caller anywhere in its Python.

**How often the two orders differ.** Measured over the CASF-2016 core set: **281 of 285**
crystal ligands are permuted. On `10gs`, 12 of 33 positions carry a node feature describing a
different element from the atom whose coordinates sit at that index.

**What it cost.** `construct_data_from_graph_gvp` builds `dis_map` from `coords`, while the
model's interaction tensor is indexed along its ligand axis by the GIN's node order — the
feature order. So the distance target was permuted against the prediction it supervises, and
`compound_pair`, the intra-ligand distance distribution, was permuted against the ligand nodes
it conditions. Measured with the authors' own `self_dock.pt` on 30 PDBbind complexes, reading
the contact MSE between the predicted map and the crystal one:

| | mean contact MSE | lower on |
|---|---|---|
| as the fork featurised the crystal ligand | 0.5953 | 2 / 30 |
| with the molecule renumbered first | **0.1276** | 28 / 30 |

Affinity predictions moved 0.65 pK on average and 1.68 at worst. Nothing raised, no shape
changed, and every stored reference reproduced perfectly — the permutation is invisible to any
check that compares a run against its own earlier output.

**The default inference path was mostly spared, and "mostly" is the point.** A fresh RDKit
conformer is built *from* the canonical SMILES, so its file order usually already is the
canonical order — but not always: 15 of the 285 core-set ligands still came out permuted,
because the sdf round trip inside conformer generation can change how RDKit perceives the
molecule. In those 15 the permutation turns out to swap symmetry-equivalent atoms, so the
measured effect on the stored embeddings is at most 9.6e-04 and on the affinity at most 7e-04,
far inside the tier tolerance. The crystal-ligand input is where the damage was, and that is
the input the trainer uses.

The fix is one `Chem.RenumberAtoms` inside `extract_torchdrug_feature_from_mol`, so the two
orders cannot drift apart again whichever molecule arrives, plus a check that the renumbering
actually took. `test_atom_order.py` is the regression test:

```bash
python test_atom_order.py --complexes /data --n 25
```

It asserts two things per ligand, on the crystal pose and on the RDKit conformer. Every atom's
element, degree and hydrogen count, decoded out of the node-feature one-hots, must match the
atom whose coordinates sit at that index — recovered from the geometry, so the test does not
depend on the featuriser having renumbered. And every bond in `edge_list` must be shorter than
2.5 A in `coords`, which is what a covalent bond between heavy atoms is. Against the code as it
was, the second check fails on 24 of 68 bonds on `10gs` with a worst "bond" of 9.40 A; against
the fixed code, 120 of 120 featurisations over 60 core-set complexes are self-consistent.

`--ids` names the complexes to check, as a list or a file of them, instead of taking the first
`--n` in sorted order. A set that is interesting is rarely a set that sorts early.

### The identity was the wrong thing to demand

Renumbering a molecule into canonical order is **not idempotent**, and the first version of both
the guard and this test assumed it was. Canonical ranking breaks ties between symmetry-equivalent
atoms arbitrarily, so a molecule with a graph automorphism lands on *an* automorphic image rather
than on the identity, and renumbering it again oscillates instead of converging. `1l83` is benzene
bound in T4 lysozyme and comes back as `[2, 1, 0, 5, 4, 3]` — a reflection of the hexagon.

On 2026-12-02 that demand rejected 54 of the 16,379 PDBbind training complexes, after a
1 h 07 min featurisation pass, and took the run down with them. Every one of the 54 was measured
and every one was harmless: the permutation preserved the bond set, and the node features were
invariant under it. That is not a coincidence, it is what an automorphism is. Under one:

* node features are constant on each symmetry class, so row *i* holds atom *i*'s features
  whichever image was emitted;
* the edge list is the preimage of the bond set under a symmetry of that set, so it *is* the
  bond set;
* `coords`, `pair_dis` and the LAS mask are read off the molecule directly and never permuted.

So the guard now states the invariant rather than the symptom: a non-identity order is accepted
when it preserves the bond graph and the node features, and rejected otherwise. Running
`test_atom_order.py --ids` over those 54 gives 105 of 107 featurisations self-consistent, with
both failures on the RDKit conformer rather than the crystal pose — `5jm4` because ETKDG places
two carbons at 0.000000 A apart, and `5ok3` because 2 of its 302 bonds stretch past 2.5 A. Those
are degenerate conformers, not atom-order disagreements, and the test now says so by name.

### Hydrogens

`read_ligand` strips them. `extract_torchdrug_feature_from_mol` takes `coords` from the molecule
and the node features from a reparse of its canonical SMILES, where hydrogens are implicit, so a
ligand read with explicit ones yields more coordinates than feature rows and trips a count assert
whose message is empty. Across the whole 16,379-complex training split exactly three ligands have
explicit hydrogens here — 1cps (18 to 16 atoms), 1mmr (35 to 33) and 4oho (33 to 32) — and all
three were among the failures. For the other 16,376 the call is a no-op, so it cannot move a
number that already exists, the CASF golden included.

### What is still dropped

Sixteen complexes out of 16,379 (0.098%) survive none of this: their mol2 gives RDKit a
`BondType.UNSPECIFIED`, and TankBind's bond featuriser has no slot for one. Inventing a slot
would change the featuriser the CASF golden is reproduced with, so `train_complexes.py` drops
them, names them in `summary.json` and in a `dropped.json` beside the cache, and **raises if more
than 1% of a split fails** — attrition is survivable, breakage must not arrive dressed as a
slightly smaller training set. `embed_complexes.py` drops nothing, because a missing complex in
an evaluation set changes the score being compared.

## Training in compute windows

`train_complexes.py` takes `--state <file>` and `--max-minutes <n>`. The state file is rewritten
after every epoch — whole, to a temporary name, then renamed, because a window can end during
the write — and carries the model, the optimiser, the best score and its epoch, the best weights
seen so far, the history, the accumulated training time, and the random streams. Resuming is the
same command again:

```bash
python train_complexes.py ... --epochs 30 --state /outputs/state.pt --max-minutes 300
python train_complexes.py ... --epochs 30 --state /outputs/state.pt --max-minutes 300   # continues
```

`history.csv` is now written after every epoch rather than once at the end, so a window that is
killed outright still leaves its curve, and `summary.json` records `compute_windows`,
`resumed_after_epoch` and `finished`.

Two details worth keeping. The shuffle order is torch's *global* generator, because
`DataLoader(shuffle=True)` draws its permutation from it — restoring `torch.get_rng_state()` is
what makes the epoch after a resume the epoch it would have been. And the numpy state is stored
as a tensor rather than as the array `np.random.get_state()` returns, because the state file is
loaded with `weights_only=True` and that loader refuses to reconstruct an ndarray; a resume file
is a pickle like any other and is opened by whatever picks the run back up.

Verified by running the same four epochs twice, once uninterrupted and once as two windows of
two. The resumed run reports `resumed after epoch 2`, the Adam step counter in the state file
reads 8 after four epochs of two batches, and the two runs' epoch 3 and 4 agree to four
significant figures — which is the agreement two independent CPU processes of this model reach
anyway, since their epoch 1 already differs in the ninth digit.

## Pretraining on MD frames

TankBind's `forward` already returns a predicted distance between every pocket residue and every
ligand atom, and the authors' own contact loss already scores it. On a molecular-dynamics frame
that label is free, so the encoder can be pretrained through the authors' head with nothing
invented in between — no head of ours, no chosen marginal of the interaction tensor, no target
definition that needs defending.

```bash
python prepare_md_frames.py --frames /frames --descriptors /frames/descriptors.csv \
    --ids /splits/train.csv --out /cache/md_train --gap 12 --stride 3 --workers 16
python pretrain_md.py --train /cache/md_train --val /cache/md_val \
    --target forecast --out /outputs --epochs 20 --device cuda:0 \
    --state /outputs/state.pt --max-minutes 300
```

`prepare_md_frames.py` featurises frames into sharded `npz` and is resumable: shards already on
disk are kept and the metadata file that marks the build complete is written last. It exists
because `TankBindDataSet` loads every protein graph into memory on construction, and because
`get_keepNode` is a Python loop over every residue that belongs in a cache rather than in the
training loop.

`pretrain_md.py` offers three targets:

| `--target` | what is predicted | head | floor to beat |
|---|---|---|---|
| `absolute` | frame n's own distance map — the authors' training objective | theirs, `self.linear` | the best constant |
| `forecast` | the distance map at frame n+gap | theirs, `self.linear` | persistence: copying frame n |
| `scalar` | descriptor columns of frame n+gap | ours, an MLP on the pooled embedding | persistence |

It writes `encoder.pt` cut with `transfer.is_head` — reused, not restated, because restating a
prefix list is how an encoder and an embedding end up naming different cuts, and that failure is
silent. On a smoke run the cut came out at 272 tensors and 1,846,236 parameters and transferred
back into a fresh model with nothing left over.

Three things this costs, all of them properties of the data rather than of the model:

- **The forecast target needs no superposition, deliberately.** A distance map computed entirely
  inside frame n+gap is invariant to the whole complex translating and tumbling between the two
  frames. Mixing frame n's protein with frame n+gap's ligand would have needed a Kabsch fit on
  the pocket backbone and made the target depend on how well that fit happened to work.
- **The residue set is not constant along a MISATO trajectory.** These frames are
  pocket-truncated per frame, and which residues survive changes: on `10gs_run_0`, frame 000
  keeps 106 residues and frame 012 keeps 112, differing by eight in both directions. So the
  forecast target is defined on the residues the two frames share, matched by chain, number,
  insertion code and residue name rather than by position, and masked where they do not. The
  input graph stays frame n's full pocket either way, so the absolute and forecast arms see the
  same inputs. Atom correspondence is checked the same way, through the canonical SMILES.
- **Persistence may be unbeatable at a 1 ns gap.** On a smoke set of eight validation frames
  from two complexes, copying frame n's map scored 0.167 against the forecast target while the
  best constant scored 0.817 — so the map barely moves in 1 ns, and a model has very little room
  between the two. That is a small sample and not a result, but it is the number to look at
  first before spending a card on this arm.

## Building the GPU image

Never built on this machine; what follows is the recipe and what an audit of `Containerfile.gpu`
found, not a build log.

```bash
podman build --format=docker -f Containerfile.gpu -t tankbind-torch:latest .
```

**It needs the network, and nothing in it can be mirrored from this repository.** The downloads
are: the base image `docker.io/mambaorg/micromamba:1.5.8`; from conda-forge `python=3.10`,
`rdkit=2024.03.5`, `biopython`, `freesasa`, `h5py`, `python-lmdb`, `mkl<2024` and `libstdcxx-ng`
with their dependencies; from PyPI `torch==2.5.1`, which is the CUDA build and pulls the
`nvidia-*` runtime wheels with it — that one line is the bulk of the several gigabytes — then
`torch_geometric`, `atom3d==0.2.6`, `torchmetrics==1.5.2`, `scikit-learn`, `numpy<2`, `pandas`,
`scipy` and `tqdm`. Everything the image needs *from the repository* is tracked, including both
checkpoints in `saved_models/`, which are plain git blobs with no LFS; no `COPY` here depends on
an untracked artefact.

Then verify, on the card, in this order. Nothing below needs more than a few minutes. `--gpus
all` is written here because it is what both engines accept; Podman will also take
`--device nvidia.com/gpu=all` where a CDI spec is installed and current.

```bash
# 1. the card is actually reachable from inside the image
podman run --rm --gpus all tankbind-torch:latest \
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. the same complexes, on the card, against a CPU run of the same image
podman run --rm --network=none --read-only --tmpfs /tmp:rw,size=2g --gpus all \
    -v /path/to/complexes:/data:ro -v /path/to/outputs:/outputs:rw,U \
    -v "$PWD/saved_models:/ckpt:ro" tankbind-torch:latest \
    sh -c 'cd /tmp && python /work/embed_complexes.py --complexes /data --model /ckpt/self_dock.pt --out /outputs/gpu.npz --workdir /outputs/work-gpu --predict /outputs/gpu.csv --device cuda:0'

# 3. the invariance and transfer checks, on the card
podman run --rm --network=none --gpus all -v /path/to/complexes:/data:ro \
    -v "$PWD/saved_models:/ckpt:ro" tankbind-torch:latest \
    sh -c 'cd /tmp && python /work/test_invariance.py --complexes /data --model /ckpt/self_dock.pt --n 2 --trials 2 --device cuda:0'

# 4. one training epoch on the card, then resume it
#    (--shm-size 4g: torch moves tensors between workers through /dev/shm, which is 64 MB by default)
```

Step 2 is the one that matters: the embeddings must agree with a CPU run of the *same image* to
the tolerance this tier already declares, and the predictions must agree more tightly than that.
A GPU run that merely finishes proves nothing.

What the audit changed, all of it unbuilt and therefore to be confirmed by the first build:

- **`scikit-learn` was an undeclared dependency.** `tankbind/metrics.py` imports
  `confusion_matrix` and `classification_report`, `tankbind/utils.py` star-imports `metrics`, and
  `tankbind/data.py` imports `utils` — so both entry points need it. It was arriving
  transitively through `atom3d`. It is named explicitly now, and the build-time check imports
  `data`, `utils` and `model` rather than only asserting the feature widths, which is what makes
  an undeclared transitive dependency fail at build time instead of in a run.
- **Nothing asserted that torch was a CUDA build.** `pip install torch==2.5.1` resolving to a CPU
  wheel would have produced an image that builds, imports, runs and is silently CPU-only. The
  check now asserts `torch.version.cuda is not None`.
- **`--device cuda:0` used to fall back to the CPU without saying so.** Both entry points read
  `args.device if torch.cuda.is_available() else "cpu"`, which turns a card that failed to appear
  into a silent CPU run: the same numbers, twenty times slower, and nothing in the output to say
  which processor produced them. They now stop and say so.
- **`numpy<2` is load-bearing, not caution.** `tankbind/data.py` builds
  `torch.tensor([<numpy bool>])`, which raises `TypeError` under numpy 2.
- **A `.dockerignore` was added** so a working tree that happens to hold `outputs/` or `memory/`
  cannot bake them into the image. Both are gitignored, so an image built from such a tree would
  differ from one built from a clean clone and nothing in the build output would say which one
  you had.

Two things the audit found and did *not* change. `requests` is imported at the top of
`tankbind/feature_utils.py` and is not declared anywhere either; it arrives transitively today,
and it is used only by `split_protein_and_ligand`, which downloads a ligand from RCSB and is on
no path here. And a comment in `Containerfile.gpu` still calls the scatter replacement
`tankbind/scatter_ops.py`; the file is `tankbind/torch_ops.py`.

One more trap for whoever builds this. `torch.load`'s default for `weights_only` flipped to
`True` in torch 2.6, and `TankBindDataSet.__init__` calls `torch.load` on its processed cache —
which holds a pandas DataFrame — without passing the argument. At the pinned 2.5.1 that is fine.
Raising the pin without touching `data.py` turns every cached dataset into an
`UnpicklingError`.

## Expected throughput

Unknown. This model has never been timed on a card, and no estimate here should be quoted as a
measurement. The only anchor that exists is one epoch over two training and two validation
complexes in 1.7 s on CPU. Memory, not arithmetic, is what the triangle stack costs: with P
pocket residues the `protein_pair` tensor is P x P x 128, which is about 9.6 MB in fp32 for a
137-residue PDBbind pocket and about 4.3 MB for a 92-residue MISATO frame, and three tensors of
that shape are re-derived in each of the five rounds.
