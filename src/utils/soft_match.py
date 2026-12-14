"""Soft matching of feature names (the paper's PI8): what a judge's feature name refers to, when the strict
lists of semantic_features.kind_of do not know it.

The atom-level score (semantic_features) already reads values leniently and collapses one-hot groups, but a
name outside its lists ("atomic type", "Oxygen (O)", "SP3 hybridization", "x-coordinate") gives the kind
"unknown", whose event matches nothing. Here such a name is resolved to a canonical kind in two more layers:

1. Rules (the lemma layer, deterministic). A name that is itself an element ("Oxygen", "Oxygen (O)",
   "N=1.0") is that element's one-hot column. Otherwise the name is split into words (snake_case,
   camelCase, punctuation), each word is normalized (lowercase, plural removed, "atomic" to "atom",
   "aromaticity" to "aromatic", ...), and the name takes the kind whose words it contains, when it
   contains words of exactly one kind; a name with words of two kinds ("hybridization/aromaticity") is
   ambiguous and stays unknown. Coordinates and indices resolve to "dropped", as in the strict lists.
2. Embeddings, for what the rules leave unknown: a table of names (built once by
   scripts/narr_embed_names.py with a sentence-embedding model, and versioned so it can be read and
   checked by hand) gives each name its nearest kind and the cosine similarity; the name takes that kind
   when the similarity is at least `tau` and beats the second kind by at least `margin`.

Each name resolves to one kind, so the soft relation is an equivalence and the maximum matching of the
paper's definition is the set intersection of the atom events. Node identifiers are never matched softly.
"""
import json
import re

from src.utils import semantic_features as sf

STOP = {'the', 'of', 'a', 'an', 'and', 'value', 'values', 'state', 'status', 'flag', 'label', 'new', 'old',
        'change', 'changed', 'property', 'attribute', 'feature', 'level', 'info', 'data'}
LEMMA = {'atomic': 'atom', 'atoms': 'atom', 'aromaticity': 'aromatic', 'aromatics': 'aromatic',
         'hybridisation': 'hybridization', 'hybridized': 'hybridization', 'hybrid': 'hybridization',
         'hydrogen': 'hydrogens', 'coordinates': 'coordinate', 'coord': 'coordinate', 'coords': 'coordinate',
         'indices': 'index', 'positions': 'position', 'charged': 'charge', 'charges': 'charge',
         'chiral': 'chirality', 'stereo': 'chirality', 'stereochemistry': 'chirality', 'elements': 'element',
         'elemental': 'element', 'types': 'type', 'identities': 'identity', 'hs': 'hydrogens'}
# Words that point to one kind when they appear in a name; "dropped" is coordinates and indices.
WORDS = {
    'element': {'element', 'identity', 'symbol', 'atomtype', 'atomicnum', 'atomicnumber'},
    'aromatic': {'aromatic'},
    'hybridization': {'hybridization', 'sp', 'sp2', 'sp3', 'sp3d', 'sp3d2', 'sp2d', 'orbital'},
    'hydrogens': {'hydrogens', 'hcount', 'numhs'},
    'charge': {'charge', 'formalcharge'},
    'chirality': {'chirality', 'chi', 'chiraltag'},
    'dropped': {'coordinate', 'index', 'position', 'idx', 'x', 'y', '2d', '3d'},
}


def words(name):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(name))
    out = []
    for word in re.split(r'[^A-Za-z0-9]+', text.lower()):
        if not word or word in STOP:
            continue
        word = LEMMA.get(word, word)
        if len(word) > 3 and word.endswith('s') and not word.endswith('ss') and word[:-1] in {w for ws in WORDS.values() for w in ws}:
            word = word[:-1]
        out.append(word)
    return out


def element_name(name):
    """The element symbol when the name itself is an element: 'Oxygen', 'Oxygen (O)', 'N=1.0', 'C'."""
    text = re.sub(r'\s*[=:]\s*[-+0-9.]+\s*$', '', str(name).strip())
    text = re.sub(r'\s*\(([A-Za-z]{1,2})\)\s*$', '', text)
    symbol = sf.ELEMENT_NAMES.get(text.lower()) or (text if text in sf.ELEMENTS else None)
    return symbol


def by_rules(name, feature_map):
    """(kind, member) from the rules layer; (None, 'dropped') for coordinates and indices, (None, 'ambiguous')
    for a name with words of two kinds (final: the embeddings do not get it), (None, None) if it does not decide."""
    symbol = element_name(name)
    if symbol is not None:
        return 'element', symbol
    found = set()
    tokens = words(name)
    joined = ''.join(tokens)
    for kind, names in sf.KIND_NAMES.items():
        if joined in names:
            return kind, None
    for word in tokens:
        for kind, vocabulary in WORDS.items():
            if word in vocabulary:
                found.add(kind)
    if found == {'dropped'}:
        return None, 'dropped'
    found.discard('dropped')
    if len(found) == 1:
        kind = found.pop()
        member = None
        if kind == 'hybridization':
            values = [w.upper() for w in tokens if w.upper() in sf.HYBRIDIZATION and w.upper() not in ('S', 'SP')]
            member = values[0] if len(values) == 1 and values[0] in feature_map else None
        return kind, member
    if len(found) > 1:
        return None, 'ambiguous'
    return None, None


def load_table(path):
    """The names of a table written by scripts/narr_embed_names.py ({} without one: rules only)."""
    return json.load(open(path))['names'] if path else {}


class Resolver:
    """Resolves a name that kind_of calls unknown. Counts which layer decided, for the paper's table."""

    def __init__(self, table=None, tau=0.7, margin=0.1, use_rules=True):
        self.table, self.tau, self.margin, self.use_rules = table or {}, tau, margin, use_rules
        self.counts = {'rules': 0, 'ambiguous': 0, 'embedding': 0, 'unresolved': 0}

    def __call__(self, name, feature_map):
        if self.use_rules:
            kind, member = by_rules(name, feature_map)
            if member == 'ambiguous':
                self.counts['ambiguous'] += 1
                return 'unknown', None
            if kind is not None or member == 'dropped':
                self.counts['rules'] += 1
                return (None, None) if member == 'dropped' else (kind, member)
        entry = self.table.get(str(name))
        if entry and entry['similarity'] >= self.tau and entry['similarity'] - entry['second_similarity'] >= self.margin:
            self.counts['embedding'] += 1
            return (None, None) if entry['kind'] == 'dropped' else (entry['kind'], None)
        self.counts['unresolved'] += 1
        return 'unknown', None
