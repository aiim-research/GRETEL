"""Answer case files with one headless `claude -p` call per file and model, from a neutral directory
(docs/narratives/PLAN_RECOURSE_ORACLE.md, track B).

    python tools/subagent_probe/run_headless.py BATCHES.json --models haiku sonnet --cwd NEUTRAL --run-dir RUN [--jobs 6]

Why not the Workflow tool: a workflow agent inherits the session's context (the request that
launched it, the project's memory index and the last commit messages), and that context can state
the hypothesis and the oracle's mechanism. A call started in NEUTRAL (a directory outside any
repository, holding the case files) receives none of it.

The agent is the Read-only prompt-responder of .claude/agents/prompt-responder.md, with the prompt
of narrate.js and judge.js. RUN gets the layout tools/subagent_probe/collect.py reads: journal.jsonl
("started" and "result" lines, labels "<model> <i>") and one agent-<session>.jsonl transcript per
call, so the collection and the audit of tool calls are the same. A label already answered in RUN
is skipped, so a second run only repeats what is missing (--redo LABEL forces one).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCHEMA = {
    'type': 'object',
    'properties': {'answers': {'type': 'array', 'items': {
        'type': 'object', 'properties': {'case': {'type': 'string'}, 'response': {'type': 'string'}},
        'required': ['case', 'response']}}},
    'required': ['answers'],
}


def prompt(batch):
    return (f"Read the file {batch['file']}. It contains {batch['n']} cases, labelled c1 to c{batch['n']}. "
            "For each case, produce the response an assistant bound by that case's SYSTEM instruction would give to its USER message, "
            "following that case's output format exactly. Treat the cases independently. Your only tool call is reading that file "
            "(in parts if it is long): open no other file or directory and use only the text of the cases. "
            "This is not a writing task for a person, so no style guide applies. "
            "Return every case with its label and its full response text.")


def agent_definition():
    text = (Path(__file__).resolve().parents[2] / '.claude/agents/prompt-responder.md').read_text()
    _, front, body = text.split('---', 2)
    description = next(line.split(':', 1)[1].strip() for line in front.splitlines() if line.startswith('description:'))
    return {'prompt-responder': {'description': description, 'prompt': body.strip(),
                                 'tools': ['Read', 'StructuredOutput']}}  # without the second, --json-schema has no tool to answer with


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batches')
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--cwd', required=True, help='neutral directory that holds the case files')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--redo', nargs='*', default=[])
    args = parser.parse_args()
    batches = json.load(open(args.batches))
    cwd = os.path.realpath(args.cwd)
    for batch in batches:
        if not os.path.realpath(batch['file']).startswith(cwd + os.sep):
            raise SystemExit(f"{batch['file']} is not inside {cwd}")
    os.makedirs(args.run_dir, exist_ok=True)
    journal = os.path.join(args.run_dir, 'journal.jsonl')
    agents_file = os.path.join(args.run_dir, 'agents.json')
    json.dump(agent_definition(), open(agents_file, 'w'))
    started, answered = {}, set()
    if os.path.exists(journal):
        for line in open(journal):
            d = json.loads(line)
            if d['type'] == 'started':
                started[d['agentId']] = d['label']
            elif d['type'] == 'result' and d.get('value') and started.get(d['agentId']) not in args.redo:
                answered.add(started[d['agentId']])
    lock = threading.Lock()

    def run(model, index):
        label = f'{model} {index + 1}'
        command = ['claude', '-p', prompt(batches[index]), '--agents', agents_file, '--agent', 'prompt-responder',
                   '--model', model, '--tools', 'Read', '--strict-mcp-config', '--output-format', 'json',
                   '--json-schema', json.dumps(SCHEMA)]
        try:
            done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=args.timeout)
            out = json.loads(done.stdout)
        except Exception as exc:  # timeout, or an output that is not JSON
            with lock:
                print(label, 'FAILED', repr(exc)[:300], flush=True)
            return
        session = out.get('session_id')
        value = out.get('structured_output')
        usage = out.get('usage') or {}
        tokens = sum(usage.get(k) or 0 for k in ('input_tokens', 'output_tokens', 'cache_creation_input_tokens',
                                                 'cache_read_input_tokens'))
        found = glob.glob(os.path.expanduser(f'~/.claude/projects/*/{session}.jsonl'))
        with lock:
            if not found:
                print(label, 'FAILED: no transcript for session', session, flush=True)
                return
            shutil.copy(found[0], os.path.join(args.run_dir, f'agent-{session}.jsonl'))
            with open(journal, 'a') as handle:
                handle.write(json.dumps({'type': 'started', 'agentId': session, 'label': label}) + '\n')
                handle.write(json.dumps({'type': 'result', 'agentId': session, 'value': value, 'tokens': tokens,
                                         'cost_usd': out.get('total_cost_usd'), 'stop': out.get('stop_reason'),
                                         'terminal': out.get('terminal_reason'), 'turns': out.get('num_turns')}) + '\n')
            print(label, 'ok' if value else f"NO ANSWER ({out.get('terminal_reason')}, {str(out.get('result'))[:200]})",
                  len((value or {}).get('answers', [])), 'answers', tokens, 'tokens', flush=True)

    jobs = [(model, i) for model in args.models for i in range(len(batches)) if f'{model} {i + 1}' not in answered]
    print(len(jobs), 'calls;', len(answered), 'labels already answered', flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for model, index in jobs:
            pool.submit(run, model, index)


if __name__ == '__main__':
    main()
