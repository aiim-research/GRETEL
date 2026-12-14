"""Atom-level scoring of feature edits for the molecular datasets (BBBP, AIDS).

The strict Reconstruction score matches feature edits column by column, with
exact from/to values. On the molecular datasets two things make that score
measure the encoding rather than the narrative:

- The truth contains columns no narrative states: the 2D drawing coordinates
  (AIDS x, y), the atom index (BBBP Idx) and AIDS' numeric element code (chem),
  which repeats the one-hot element columns.
- One chemical change spans several one-hot columns (N to O in AIDS is N 1->0
  and O 0->1; SP2 to SP3 in BBBP is SP2 1->0 and SP3 0->1), while judges write
  it as one change with names ("hybridization": "SP2" -> "SP3",
  "element": "N" -> "O") or with quoted numbers ("1.0").

This module turns both the truth and a judge's raw answer into the same atom
events, (kind, node, to): kind is element, aromatic, hybridization, hydrogens,
charge or chirality, and the event is the value the atom ends with (its from
value is the factual one, so it carries no extra information). Coordinates and
indices are dropped on both sides. Nothing is read from the factual graph: an
answer whose value cannot be read as one of the kind's values gives an event
with value None, which matches nothing.

Pure functions, so the same code scores every narrator, arm and judge.
"""
import math
import re

from src.utils.probe_common import node_index

ELEMENTS = {'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12,
            'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Co': 27, 'Ni': 28, 'Cu': 29,
            'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Sn': 50,
            'Sb': 51, 'Te': 52, 'I': 53, 'Ho': 67, 'Tb': 65, 'W': 74, 'Pt': 78, 'Au': 79, 'Hg': 80, 'Tl': 81,
            'Pb': 82, 'Bi': 83}
ELEMENT_NAMES = {'hydrogen': 'H', 'boron': 'B', 'carbon': 'C', 'nitrogen': 'N', 'oxygen': 'O', 'fluorine': 'F',
                 'sodium': 'Na', 'magnesium': 'Mg', 'silicon': 'Si', 'phosphorus': 'P', 'sulfur': 'S',
                 'sulphur': 'S', 'chlorine': 'Cl', 'potassium': 'K', 'cobalt': 'Co', 'nickel': 'Ni', 'copper': 'Cu',
                 'zinc': 'Zn', 'arsenic': 'As', 'selenium': 'Se', 'bromine': 'Br', 'iodine': 'I', 'tin': 'Sn',
                 'platinum': 'Pt', 'gold': 'Au', 'mercury': 'Hg', 'lead': 'Pb', 'lithium': 'Li', 'germanium': 'Ge'}
SYMBOL_OF = {z: s for s, z in ELEMENTS.items()}
HYBRIDIZATION = ('UNSPECIFIED', 'S', 'SP', 'SP2', 'SP3', 'SP2D', 'SP3D', 'SP3D2', 'OTHER')
CHIRALITY = ('CHI_UNSPECIFIED', 'CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW', 'CHI_OTHER', 'CHI_TETRAHEDRAL',
             'CHI_ALLENE', 'CHI_SQUAREPLANAR', 'CHI_TRIGONALBIPYRAMIDAL', 'CHI_OCTAHEDRAL')
DROPPED = {'x', 'y', 'idx', 'chem', 'coordinate', 'coordinates', 'position', 'index'}
KIND_NAMES = {
    'element': {'element', 'atom', 'atomtype', 'atomicnum', 'atomicnumber', 'atomsymbol', 'symbol', 'type',
                'elementtype', 'atomelement', 'z', 'heteroatom', 'atomidentity', 'identity'},
    'aromatic': {'isaromatic', 'aromatic', 'aromaticity', 'aromaticflag'},
    'hybridization': {'hybridization', 'hybridisation', 'hybrid', 'hyb', 'hybridizationstate', 'orbital'},
    'hydrogens': {'numexpliciths', 'numhs', 'explicithydrogens', 'hydrogens', 'hcount', 'numhydrogens',
                  'explicitHs'.lower(), 'hydrogencount', 'totalhs', 'numexplicithydrogens', 'implicithydrogens'},
    'charge': {'formalcharge', 'charge'},
    'chirality': {'chirality', 'chiraltag', 'chiral', 'stereo', 'stereochemistry'},
}


def _key(text):
    return re.sub(r'[^a-z0-9]', '', str(text).lower())


def _number(value):
    """A finite float from a number or a numeric string (with optional "X=" prefix), else None."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip().split('=')[-1].strip()
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _element(value):
    """An element symbol from a symbol, a name, an atomic number or "O=1.0"."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        head = re.split(r'[=\s(]', text)[0] if text else ''
        for candidate in (text, head):
            if candidate in ELEMENTS:
                return candidate
            if candidate.capitalize() in ELEMENTS and len(candidate) <= 2:
                return candidate.capitalize()
            if candidate.lower() in ELEMENT_NAMES:
                return ELEMENT_NAMES[candidate.lower()]
    number = _number(value)
    if number is not None and number.is_integer() and int(number) in SYMBOL_OF:
        return SYMBOL_OF[int(number)]
    return None


def _flag(value):
    if isinstance(value, str):
        text = _key(value)
        if text in ('aromatic', 'true', 'yes', 'aromaticring'):
            return 1.0
        if text in ('nonaromatic', 'notaromatic', 'false', 'no', 'aliphatic', 'none'):
            return 0.0
    number = _number(value)
    return number if number in (0.0, 1.0) else None


def _category(value, names):
    if value is None:
        return None
    text = _key(value).upper()
    for name in names:
        if text == _key(name).upper() or text == _key(name.replace('CHI_', '')).upper():
            return name
    return None


def _value(kind, value):
    if kind == 'element':
        return _element(value)
    if kind == 'aromatic':
        return _flag(value)
    if kind == 'hybridization':
        return _category(value, HYBRIDIZATION)
    if kind == 'chirality':
        return _category(value, CHIRALITY)
    return _number(value)


def kind_of(feature, feature_map):
    """(kind, column member) for a feature name: a one-hot column gives its group and member."""
    if isinstance(feature, int) and not isinstance(feature, bool):
        names = {v: k for k, v in feature_map.items()}
        feature = names.get(feature, feature)
    text = str(feature).strip()
    key = _key(text)
    if key in DROPPED:
        return None, None
    if text in feature_map or text.upper() in {k.upper() for k in feature_map}:
        exact = next(k for k in feature_map if k.upper() == text.upper())
        # "S" is a hybridization column in BBBP and sulfur in AIDS: the map says which.
        if exact in HYBRIDIZATION and 'SP3' in feature_map:
            return 'hybridization', exact
        if exact in CHIRALITY:
            return 'chirality', exact
        if exact in ELEMENTS:
            return 'element', exact
    for kind, names in KIND_NAMES.items():
        if key in names:
            return kind, None
    if text.upper() in HYBRIDIZATION and 'SP3' in feature_map:
        return 'hybridization', text.upper()
    if _element(text) is not None and len(text) <= 2:
        return 'element', _element(text)
    return 'unknown', None


def truth_events(truth, feature_map):
    """Atom events of a ground-truth delta (exact numeric transitions, one-hot groups collapsed)."""
    events = set()
    onehot = {}
    for change in truth.get('features_changed') or []:
        kind, member = kind_of(change['feature'], feature_map)
        node = int(change['node'])
        if kind is None or kind == 'unknown':
            continue
        if member is not None:
            if float(change['to']) == 1.0:
                onehot[(kind, node)] = member
            else:
                onehot.setdefault((kind, node), None)
            continue
        events.add((kind, node, _value(kind, change['to'])))
    for (kind, node), member in onehot.items():
        events.add((kind, node, member))
    return events


def answer_events(raw_features, feature_map, resolve=None):
    """Atom events of a judge's raw features_changed list, read leniently.

    ``resolve(name, feature_map)`` -> (kind, member) is asked about the names kind_of calls unknown (the soft
    matcher of src/utils/soft_match.py); without it they stay unknown. Raises ValueError only when the list is
    not a list of objects with a node."""
    if not isinstance(raw_features, list):
        raise ValueError('features_changed must be a list')
    events = set()
    onehot = {}
    for change in raw_features:
        if not isinstance(change, dict) or 'node' not in change:
            raise ValueError('Feature changes need a node')
        node = node_index(change['node'])
        kind, member = kind_of(change.get('feature', ''), feature_map)
        if kind == 'unknown' and resolve is not None:
            kind, member = resolve(change.get('feature', ''), feature_map)
        if kind is None:
            continue
        to = change.get('to')
        if member is not None:
            # A one-hot column: a number says whether the atom ends in it; a name says where it ends.
            number = _number(to)
            if number is not None:
                if number == 1.0:
                    onehot[(kind, node)] = member
                else:
                    onehot.setdefault((kind, node), None)
                continue
            events.add((kind, node, _value(kind, to)))
            continue
        events.add((kind, node, _value(kind, to) if kind != 'unknown' else None))
    for (kind, node), member in onehot.items():
        events.add((kind, node, member))
    return events


def f1(truth, prediction):
    if not truth and not prediction:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    tp = len(truth & prediction)
    precision = tp / len(prediction) if prediction else 0.0
    recall = tp / len(truth) if truth else 0.0
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': precision, 'recall': recall, 'f1': score}
