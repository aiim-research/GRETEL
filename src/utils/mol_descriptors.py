"""Molecular descriptors computed from a GRETEL molecular graph, for the descriptor oracle.

The graph is what the GCN oracle of BBBP reads after OracleView: the atoms with their
RDKit columns (AtomicNum, FormalCharge, NumExplicitHs, IsAromatic, chirality and
hybridization one-hot) and the adjacency, without bond orders. The descriptors are the
textbook drivers of blood-brain barrier permeability (polar surface area, hydrogen-bond
donors and acceptors, size, lipophilic atoms, charge), so a model over them decides with a
mechanism that is the same wherever in the molecule an edit happens.

Without bond orders the hydrogens are estimated: an atom has valence - degree - pi
hydrogens, never fewer than the explicit hydrogens RDKit recorded, where pi is 1 for an
aromatic atom and, for the others, comes from double bonds placed by _multiple_bonds (2 for
an sp atom that takes one, a triple bond). On the 2039 BBBP molecules this matches RDKit's
hydrogen count on most N and O atoms, and the polar surface area correlates 0.999 with
RDKit's TPSA. The polar surface area
uses Ertl et al.'s (2000) contributions for N and O keyed on what the graph tells:
aromaticity, number of heavy neighbours, hydrogens, pi and charge.

Pure numpy, so the oracle, the tests and the diagnostics compute the same numbers.
"""
import numpy as np

VALENCE = {1: 1, 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1, 34: 2, 35: 1, 53: 1}
HALOGENS = (9, 17, 35, 53)
HYBRIDIZATION = ('UNSPECIFIED', 'S', 'SP', 'SP2', 'SP3', 'SP2D', 'SP3D', 'SP3D2', 'OTHER')
NAMES = ('heavy_atoms', 'tpsa', 'hbd', 'hba', 'carbons', 'aromatic_atoms', 'halogens', 'sulfur',
         'charged_atoms', 'rings', 'fraction_sp3')


def _hybridization(row, columns):
    present = [name for name in HYBRIDIZATION if name in columns and row[columns[name]] == 1.0]
    return present[0] if present else 'UNSPECIFIED'


def _valence(z, charge):
    valence = VALENCE.get(z, 0)
    if z in (7, 8):
        valence += charge  # N+ has four bonds, O- has one
    return valence


def _multiple_bonds(features, adjacency, columns, degree):
    """Non-aromatic atoms that carry a double (or, for sp atoms, triple) bond.

    RDKit calls sp2 every conjugated atom, so an amide N or a phenol O is sp2 without a double
    bond of its own. The double bonds are placed by a maximum-weight matching among the
    non-aromatic sp2 and sp atoms that still have free valence, preferring a terminal O
    (a carbonyl): an acid or an amide then gets C=O and keeps its OH or NH. Before that, the
    terminal neutral O atoms of an S or P (S=O, P=O, which RDKit does not call sp2 on the S
    or P side) take their double bonds: up to degree - 2 of them on an S (one on a
    sulfoxide, two on a sulfone or sulfonamide) and one on a P."""
    import networkx as nx
    atomic = np.round(features[:, columns['AtomicNum']]).astype(int)
    charges = np.round(features[:, columns['FormalCharge']]).astype(int) if 'FormalCharge' in columns \
        else np.zeros(len(features), dtype=int)
    matched = set()
    for i in np.nonzero((atomic == 16) | (atomic == 15))[0]:
        oxygens = [int(v) for v in np.nonzero(adjacency[i])[0]
                   if atomic[v] == 8 and degree[v] == 1 and charges[v] == 0]
        slots = max(0, int(degree[i]) - 2) if atomic[i] == 16 else 1
        matched.update(oxygens[:slots])
    candidates = {}
    for i, row in enumerate(features):
        z = int(round(row[columns['AtomicNum']]))
        if z <= 0 or i in matched or (('IsAromatic' in columns) and row[columns['IsAromatic']]):
            continue
        if _hybridization(row, columns) not in ('SP2', 'SP'):
            continue
        charge = int(round(row[columns['FormalCharge']])) if 'FormalCharge' in columns else 0
        explicit = int(round(row[columns['NumExplicitHs']])) if 'NumExplicitHs' in columns else 0
        if _valence(z, charge) - int(degree[i]) - explicit >= 1:
            candidates[i] = z
    graph = nx.Graph()
    for u in candidates:
        for v in np.nonzero(adjacency[u])[0]:
            v = int(v)
            if v in candidates and u < v:
                terminal_o = any(candidates[w] == 8 and degree[w] == 1 for w in (u, v))
                graph.add_edge(u, v, weight=10 + (3 if terminal_o else 0))
    for u, v in nx.max_weight_matching(graph):
        matched.update((u, v))
    return matched


def atoms(node_features, adjacency, columns):
    """One dict per real atom: element, charge, aromaticity, heavy degree, pi and hydrogens.

    Atoms with atomic number 0 (padding) are skipped."""
    out = []
    features = np.asarray(node_features)
    adjacency = np.asarray(adjacency) != 0
    degree = adjacency.sum(axis=1)
    multiple = _multiple_bonds(features, adjacency, columns, degree)
    for index, row in enumerate(features):
        z = int(round(row[columns['AtomicNum']]))
        if z <= 0:
            continue
        charge = int(round(row[columns['FormalCharge']])) if 'FormalCharge' in columns else 0
        aromatic = bool(row[columns['IsAromatic']]) if 'IsAromatic' in columns else False
        hybrid = _hybridization(row, columns)
        if aromatic:
            pi = 1
        elif index in multiple:
            pi = 2 if hybrid == 'SP' else 1
        else:
            pi = 0
        explicit = int(round(row[columns['NumExplicitHs']])) if 'NumExplicitHs' in columns else 0
        hydrogens = max(explicit, _valence(z, charge) - int(degree[index]) - pi)
        out.append({'z': z, 'charge': charge, 'aromatic': aromatic, 'degree': int(degree[index]), 'pi': pi,
                    'hydrogens': hydrogens, 'sp3': hybrid == 'SP3'})
    return out


def polar_surface(atom):
    """Ertl's TPSA contribution of one N or O atom, 0 for any other element."""
    z, d, h, pi, q, aromatic = atom['z'], atom['degree'], atom['hydrogens'], atom['pi'], atom['charge'], atom['aromatic']
    if z == 7:
        if aromatic:
            return 15.79 if h else (12.89 if d == 2 else 4.41)
        if q > 0:
            return {0: 0.0 if d == 4 else 11.68, 1: 4.44, 2: 16.61, 3: 25.59}.get(h, 25.59)
        if pi == 2:
            return 23.79  # nitrile N
        if pi == 1:
            return 23.85 if h else 12.36  # =NH or =N-
        return {0: 3.24, 1: 12.03, 2: 26.02}.get(h, 26.02)
    if z == 8:
        if aromatic:
            return 13.14
        if q < 0:
            return 23.06
        if pi == 1 and d == 1:
            return 17.07  # carbonyl O
        return 20.23 if h else 9.23
    return 0.0


def descriptors(node_features, adjacency, columns):
    """The NAMES descriptors of one molecular graph, as a float array."""
    adjacency = np.asarray(adjacency)
    real = atoms(node_features, adjacency, columns)
    n = len(real)
    polar = [a for a in real if a['z'] in (7, 8)]
    edges = int(np.count_nonzero(np.triu(adjacency != 0, 1)))
    shown = np.asarray(node_features)[:, columns['AtomicNum']] > 0
    sub = adjacency[np.ix_(shown, shown)] != 0
    components = _components(sub)
    return np.array([
        n,
        sum(polar_surface(a) for a in polar),
        sum(1 for a in polar if a['hydrogens'] > 0),
        len(polar),
        sum(1 for a in real if a['z'] == 6),
        sum(1 for a in real if a['aromatic']),
        sum(1 for a in real if a['z'] in HALOGENS),
        sum(1 for a in real if a['z'] == 16),
        sum(1 for a in real if a['charge'] != 0),
        max(0, edges - n + components),
        (sum(1 for a in real if a['sp3'] and a['z'] == 6) / max(1, sum(1 for a in real if a['z'] == 6))),
    ], dtype=float)


def _components(adjacency):
    n = len(adjacency)
    seen, count = np.zeros(n, dtype=bool), 0
    for start in range(n):
        if seen[start]:
            continue
        count += 1
        stack = [start]
        seen[start] = True
        while stack:
            u = stack.pop()
            for v in np.nonzero(adjacency[u])[0]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
    return count


def instance_descriptors(instance, columns):
    return descriptors(instance.node_features, instance.data, columns)
