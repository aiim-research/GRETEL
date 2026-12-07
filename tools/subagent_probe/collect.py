"""Collect the answers of a subagent workflow run and audit its agents' tool calls
(docs/narratives/PLAN_RECOURSE_ORACLE.md).

    python tools/subagent_probe/collect.py RUN_DIR BATCHES.json LABEL=NAME [LABEL=NAME ...] --out answers.json

RUN_DIR is the workflow's transcript directory (it holds journal.jsonl and agent-*.jsonl).
The answers file maps "NAME|<case key>" to the raw response; running again on another run adds to it.
An agent labelled "<LABEL> <i>" answered batch i (1-based) of BATCHES.json.
Every tool call that is not a Read of the agent's own case file (or the StructuredOutput
answer) is reported, and that agent's answers are dropped.
"""
import json, glob, os, sys
run, batches_path = sys.argv[1], sys.argv[2]
out = sys.argv[sys.argv.index('--out') + 1]
pairs = dict(a.split('=') for a in sys.argv[3:sys.argv.index('--out')])
batches = json.load(open(batches_path))
labels, results = {}, {}
for line in open(os.path.join(run, 'journal.jsonl')):
    d = json.loads(line)
    if d.get('type') == 'started':
        labels[d['agentId']] = d['label']
    elif d.get('type') == 'result':
        results[d.get('agentId')] = d
answers = json.load(open(out)) if os.path.exists(out) else {}
bad = []
for agent_id, label in labels.items():
    prefix, index = label.rsplit(' ', 1)
    if prefix not in pairs:
        continue
    batch = batches[int(index) - 1]
    violations = []
    path = os.path.join(run, f'agent-{agent_id}.jsonl')
    for line in open(path):
        m = json.loads(line).get('message', {})
        for block in m.get('content', []) if isinstance(m.get('content'), list) else []:
            if block.get('type') == 'tool_use':
                name, args = block.get('name'), block.get('input', {})
                if name == 'StructuredOutput' or (name == 'Read' and args.get('file_path') == batch['file']):
                    continue
                violations.append((name, json.dumps(args)[:160]))
    result = results.get(agent_id)
    value = result.get('value', result.get('result')) if result else None
    if violations or not value:
        bad.append((label, violations, 'no result' if not value else ''))
        continue
    for a in value['answers']:
        key = batch['cases'].get(a['case'])
        if key:
            answers[f"{pairs[prefix]}|{key}"] = a['response']
json.dump(answers, open(out, 'w'), indent=1)
print(len(labels), 'agents;', len(bad), 'dropped:', bad)
print(len(answers), 'answers in', out)
