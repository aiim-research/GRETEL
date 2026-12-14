"""Build the embedding table of the soft matcher (src/utils/soft_match.py): for every feature name a judge
used that the strict lists do not know, its nearest kind of atom attribute and the cosine similarity, and the
second kind. The table is versioned (lab/config/narratives/soft_match_names.json) so the soft score needs no
model and every decision can be read by hand; the threshold is applied when scoring.

Runs in its own environment, apart from GRTL (sentence-transformers and a CPU torch):

    uv venv ~/.venvs/gretel-embed --python 3.12
    VIRTUAL_ENV=~/.venvs/gretel-embed uv pip install --index-url https://download.pytorch.org/whl/cpu torch
    VIRTUAL_ENV=~/.venvs/gretel-embed uv pip install sentence-transformers
    python scripts/narr_rescore.py --run-root RUN ... --list-unknown names.json          # GRTL: the names
    ~/.venvs/gretel-embed/bin/python scripts/narr_embed_names.py names.json lab/config/narratives/soft_match_names.json

A kind is described by a few short phrases and a name's similarity to the kind is its best similarity to them.
"dropped" (coordinates, indices) is a kind too, so a coordinate is not pulled into a chemical attribute.
"""
import json
import sys

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
VOCABULARY = {
    'element': ['element', 'atom type', 'atomic number', 'chemical element', 'atom symbol'],
    'aromatic': ['aromatic', 'aromaticity', 'aromatic ring membership'],
    'hybridization': ['hybridization', 'orbital hybridization', 'hybridization state'],
    'hydrogens': ['number of hydrogens', 'explicit hydrogens', 'hydrogen count'],
    'charge': ['formal charge', 'charge'],
    'chirality': ['chirality', 'chiral tag', 'stereochemistry'],
    'dropped': ['coordinates', 'x coordinate', 'y coordinate', 'atom index', 'position'],
}


def main(source, destination):
    from sentence_transformers import SentenceTransformer
    names = sorted({str(name) for name in json.load(open(source))})
    model = SentenceTransformer(MODEL, revision=REVISION, device='cpu')
    phrases = [(kind, phrase) for kind, values in VOCABULARY.items() for phrase in values]
    vocabulary = model.encode([phrase for _, phrase in phrases], normalize_embeddings=True)
    vectors = model.encode(names, normalize_embeddings=True)
    table = {}
    for name, similarities in zip(names, vectors @ vocabulary.T):
        best = {}
        for (kind, _), value in zip(phrases, similarities):
            best[kind] = max(best.get(kind, -1.0), float(value))
        (kind, value), (second, second_value) = sorted(best.items(), key=lambda item: -item[1])[:2]
        table[name] = {'kind': kind, 'similarity': round(value, 4), 'second_kind': second,
                       'second_similarity': round(second_value, 4)}
    with open(destination, 'w') as handle:
        json.dump({'model': MODEL, 'revision': REVISION, 'vocabulary': VOCABULARY, 'names': table},
                  handle, indent=1, sort_keys=True)
    print(len(table), 'names written to', destination)


if __name__ == '__main__':
    main(*sys.argv[1:3])
