#!/usr/bin/env python3
"""Unit checks for src/utils/mol_descriptors.py against RDKit on small molecules.

Needs RDKit and networkx (the GRTL environment). Run from the repo root with either of:

    PYTHONPATH=. python tests/mol_descriptors_unit.py
    PYTHONPATH=. python -m pytest tests/mol_descriptors_unit.py
"""
from types import SimpleNamespace

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.dataset.generators.mol_gen import mol_to_matrices, rdk_edge_features_map, rdk_node_features_map
from src.utils import mol_descriptors as md

NODE_MAP = rdk_node_features_map()
DATASET = SimpleNamespace(node_features_map=NODE_MAP, edge_features_map=rdk_edge_features_map())


def describe(smiles):
    adjacency, features, _ = mol_to_matrices(Chem.MolFromSmiles(smiles), DATASET)
    return dict(zip(md.NAMES, md.descriptors(features, adjacency, NODE_MAP)))


def tpsa(smiles):
    return rdMolDescriptors.CalcTPSA(Chem.MolFromSmiles(smiles))


def test_polar_surface_matches_rdkit_on_common_groups():
    for smiles in ('CCO', 'CC(=O)O', 'CC(N)=O', 'c1ccncc1', 'CC#N', 'CS(C)=O', 'CS(N)(=O)=O', 'COC',
                   'c1cc[nH]c1', 'CC(=O)Nc1ccc(O)cc1', 'C[N+](C)(C)C', 'CN(C)C', 'CC=NC'):
        assert abs(describe(smiles)['tpsa'] - tpsa(smiles)) < 0.01, smiles


def test_donors_acceptors_and_size():
    paracetamol = describe('CC(=O)Nc1ccc(O)cc1')
    assert paracetamol['heavy_atoms'] == 11
    assert paracetamol['hbd'] == 2  # the amide NH and the phenol OH
    assert paracetamol['hba'] == 3
    assert paracetamol['aromatic_atoms'] == 6
    assert paracetamol['rings'] == 1
    assert describe('CC(=O)O')['hbd'] == 1  # the acid keeps one OH, the other O is the carbonyl
    assert describe('CS(C)=O')['hbd'] == 0  # the sulfoxide O is double-bonded


def test_halogens_charge_and_sp3_fraction():
    values = describe('ClC(Cl)(Cl)C[NH3+]')
    assert values['halogens'] == 3
    assert values['charged_atoms'] == 1
    assert values['fraction_sp3'] == 1.0
    assert describe('c1ccccc1')['fraction_sp3'] == 0.0


def test_the_same_edit_moves_the_descriptors_the_same_way_anywhere():
    # Carbon to nitrogen (an NH in a chain) adds one donor and 12.03 of polar surface wherever it happens
    base = describe('CCCCCC')
    for variant in ('CNCCCC', 'CCNCCC', 'CCCNCC'):
        moved = describe(variant)
        assert moved['hbd'] - base['hbd'] == 1
        assert abs(moved['tpsa'] - base['tpsa'] - 12.03) < 1e-9


if __name__ == '__main__':
    for name, function in list(globals().items()):
        if name.startswith('test_'):
            function()
            print('ok', name)
