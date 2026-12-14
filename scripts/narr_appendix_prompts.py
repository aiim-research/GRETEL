"""The paper's appendix of prompts, taken from the requests a run really sent (judge_request of the saved
records), not from the code: the narrator's generation, the Reconstruction extraction, the Consistency
judge (inversion test) and Recourse with and without the explanation, for one instance and arm.

System messages and prose (domain text, narratives, instructions) are reproduced whole. Only the lines that
serialize a graph (nodes, edges, edge attributes, node and graph features) are cut at --cut characters and
marked with [...], and every line is wrapped at --width columns for a LaTeX verbatim block.

    python scripts/narr_appendix_prompts.py --run-root RUN --narrator N --judge J --output prompts.tex
"""
import argparse
import glob
import json
import os
import textwrap


GRAPH_LINES = ('Nodes:', 'Edges', 'Edge ', 'Node features', 'Graph features', 'Feature columns')


def lines(text, cut, width, whole=False):
    out = []
    for line in str(text).splitlines() or ['']:
        if not whole and line.startswith(GRAPH_LINES) and len(line) > cut:
            line = line[:cut].rstrip() + ' [...]'
        out.extend(textwrap.wrap(line, width, break_long_words=True, replace_whitespace=False,
                                 drop_whitespace=False) or [''])
    return '\n'.join(out)


def block(title, request, cut, width):
    for part in ('system', 'prompt'):
        if '\\end{verbatim}' in request[part]:
            raise ValueError('A prompt contains the end of a verbatim block')
    return (f'\\spara{{{title}}}\n'
            '{\\footnotesize\n\\begin{verbatim}\n'
            '=== SYSTEM ===\n' + lines(request['system'], cut, width, whole=True) + '\n'
            '=== USER ===\n' + lines(request['prompt'], cut, width) + '\n'
            '\\end{verbatim}\n}\n')


def record(run, narrator, judge, probe, condition, source, arm):
    for path in glob.glob(os.path.join(run, 'probes', narrator, judge, '*', probe, condition, '*.json')):
        data = json.load(open(path))
        if os.path.basename(data['source']) == source:
            return next(cf for cf in data['counterfactuals'] if cf.get('arm') == arm)
    raise ValueError(f'No {probe} record for {source}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-root', required=True)
    parser.add_argument('--narrator', required=True)
    parser.add_argument('--judge', required=True)
    parser.add_argument('--arm', default='minimized')
    parser.add_argument('--cut', type=int, default=200)
    parser.add_argument('--width', type=int, default=72)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    path = sorted(glob.glob(os.path.join(args.run_root, 'generated', args.narrator, 'probe_inputs', '*.json')))[0]
    source = os.path.basename(path)
    generation = next(cf for cf in json.load(open(path))['data']['counterfactuals'] if cf['arm'] == args.arm)
    recon = record(args.run_root, args.narrator, args.judge, 'reconstruction', 'ctx-off_mode-dict', source, args.arm)
    consistency = record(args.run_root, args.narrator, args.judge, 'consistency', 'ctx-off_mode-dict_test-inversion',
                         source, args.arm)
    recourse = record(args.run_root, args.narrator, args.judge, 'recourse', 'ctx-off_mode-dict_k-record', source, args.arm)
    parts = [('Generación (narrador, narrativa directa).', generation['direct_generation']['judge_request']),
             ('Extracción de \\recon (CTX-OFF, MODE-dict).', recon['judge_request']),
             ('Juez de \\consistency (prueba de inversión).', consistency['judge_request']),
             ('\\recourse con explicación.', recourse['with_explanation']['judge_request']),
             ('\\recourse sin explicación (control).', recourse['without_explanation']['judge_request'])]
    header = (f'% Generado por scripts/narr_appendix_prompts.py de GRETEL desde {os.path.basename(os.path.normpath(args.run_root))},\n'
              f'% narrador {args.narrator}, juez {args.judge}, instancia {source}, brazo {args.arm}. No editar a mano.\n')
    with open(args.output, 'w') as handle:
        handle.write(header + '\n'.join(block(title, request, args.cut, args.width) for title, request in parts))
    print('prompts of', source, 'written to', args.output)


if __name__ == '__main__':
    main()
