"""Unit tests of the Claude CLI backend (src/LLMexplaneability/claude_cli.py) with a fake `claude` executable,
and of fleet skipping local models. Run with: python -m unittest tests.claude_cli_unit"""
import copy
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from src.LLMexplaneability import claude_cli

ROOT = Path(__file__).resolve().parents[1]

FAKE = r'''#!/usr/bin/env python3
import json, os, sys, uuid
args = sys.argv[1:]
prompt = sys.stdin.read()
log = os.environ['FAKE_CLAUDE_LOG']
with open(log, 'a') as f:
    f.write(json.dumps({'args': args, 'cwd': os.getcwd(), 'prompt': prompt}) + '\n')
model = args[args.index('--model') + 1]
system = args[args.index('--system-prompt') + 1]
if prompt.startswith('BILL'):
    print(json.dumps({'type': 'result', 'subtype': 'error_during_execution', 'is_error': True,
                      'result': 'Your credit balance is too low to run this request.'}))
    sys.exit(1)
if prompt.startswith('FAIL'):
    print(json.dumps({'type': 'result', 'subtype': 'error_during_execution', 'is_error': True, 'result': 'boom'}))
    sys.exit(1)
print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False,
                  'result': f'{model}|{system}|{prompt}|{uuid.uuid4().hex}',
                  'modelUsage': {model: {'inputTokens': 10, 'outputTokens': 5, 'costUSD': 0.01}}}))
'''


class ClaudeCLITest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bin = root / 'bin'
        self.bin.mkdir()
        exe = self.bin / 'claude'
        exe.write_text(FAKE)
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        self.log = root / 'calls.jsonl'
        self.cache = str(root / 'cache')
        self.env = {'PATH': str(self.bin) + os.pathsep + os.environ['PATH'], 'FAKE_CLAUDE_LOG': str(self.log)}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)

    def tearDown(self):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    def calls(self):
        if not self.log.exists():
            return []
        with open(self.log) as f:
            return [json.loads(line) for line in f]

    def test_isolated_call_and_cache(self):
        first = claude_cli.ask('m', 'high', 'SYS', 'hello', None, self.cache)
        self.assertTrue(first.startswith('m|SYS|hello|'))
        call = self.calls()[0]
        args = call['args']
        # The probe's system prompt replaces Claude Code's; no tools, settings, MCP servers or session.
        self.assertEqual(args[args.index('--system-prompt') + 1], 'SYS')
        self.assertEqual(args[args.index('--tools') + 1], '')
        self.assertEqual(args[args.index('--setting-sources') + 1], '')
        for flag in ('--strict-mcp-config', '--no-session-persistence', '-p'):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index('--effort') + 1], 'high')
        self.assertFalse(Path(call['cwd']).exists(), 'the neutral directory is removed after the call')
        self.assertNotIn('GRETEL', call['cwd'])
        # A second request is served by the cache, with the record of the call next to it.
        self.assertEqual(claude_cli.ask('m', 'high', 'SYS', 'hello', None, self.cache), first)
        self.assertEqual(len(self.calls()), 1)
        record = claude_cli.read_cached(self.cache, 'm', 'high', 'SYS', 'hello')
        self.assertEqual(record['model_usage']['m']['costUSD'], 0.01)
        # Another effort or another seed is another entry.
        claude_cli.ask('m', 'low', 'SYS', 'hello', None, self.cache)
        claude_cli.ask('m', 'high', 'SYS', 'hello', 1, self.cache)
        self.assertEqual(len(self.calls()), 3)

    def test_offline_and_failures(self):
        with self.assertRaises(RuntimeError):
            claude_cli.ask('m', 'high', 'SYS', 'never asked', None, self.cache, offline=True)
        self.assertEqual(self.calls(), [])
        with self.assertRaises(RuntimeError):
            claude_cli.ask('m', 'high', 'SYS', 'FAIL now', None, self.cache, retries=1, retry_sleep=0)
        self.assertEqual(len(self.calls()), 2)
        self.assertIsNone(claude_cli.read_cached(self.cache, 'm', 'high', 'SYS', 'FAIL now'))

    def test_billing_refusal_stops_without_retry(self):
        with self.assertRaises(claude_cli.BillingStop):
            claude_cli.ask('m', 'high', 'SYS', 'BILL me', None, self.cache, retries=5, retry_sleep=0)
        self.assertEqual(len(self.calls()), 1, 'a billing refusal is never retried')

    def test_a_partial_cache_marks_only_the_missing_prompts(self):
        llm = claude_cli.ClaudeCLILLM.__new__(claude_cli.ClaudeCLILLM)
        llm.model, llm.effort, llm.jobs = 'm', 'high', 2
        llm.options = {'cache_dir': self.cache, 'offline': False, 'timeout': 60, 'retries': 0, 'retry_sleep': 0}
        llm.explain_many([('S', 'filled')])              # one prompt is in the cache, the others are not
        llm.options['offline'] = True
        answers = llm.explain_many([('S', 'missing one'), ('S', 'filled'), ('S', 'missing two')])
        self.assertIsNone(answers[0])
        self.assertIn('filled', answers[1])
        self.assertIsNone(answers[2])
        self.assertEqual(len(self.calls()), 1, 'offline never calls')

    def test_explain_many_order_and_seeds(self):
        llm = claude_cli.ClaudeCLILLM.__new__(claude_cli.ClaudeCLILLM)
        llm.model, llm.effort, llm.jobs = 'm', 'high', 4
        llm.options = {'cache_dir': self.cache, 'offline': False, 'timeout': 60, 'retries': 0, 'retry_sleep': 0}
        pairs = [('S', 'a'), ('S', 'b'), ('S', 'a'), ('S', 'c')]
        answers = llm.explain_many(pairs, seeds=[0, 0, 1, 0])
        self.assertEqual([a.split('|')[2] for a in answers], ['a', 'b', 'a', 'c'])
        # Seed 0 is the base sample, seed 1 the second one: two calls for "a".
        self.assertEqual(len(self.calls()), 4)
        self.assertNotEqual(answers[0], answers[2])
        self.assertEqual(llm.explain_many([('S', 'a')]), [answers[0]])
        self.assertEqual(len(self.calls()), 4)


class LocalModelsNeverCall(unittest.TestCase):

    def test_check_models_refuses_a_local_entry_that_could_call(self):
        from scripts import paper_probe_matrix as matrix
        local = {'family': 'claude', 'local': True, 'class': 'src.LLMexplaneability.claude_cli.ClaudeCLILLM',
                 'parameters': {'model': 'claude-x', 'offline': True}}
        config = {'slurm': {'tiers': ['s']}, 'generators': [{'id': 'claude-x', **copy.deepcopy(local)}],
                  'judges': [], 'model_defaults': {}}
        matrix.check_models(config)                      # offline true is accepted
        for value in (False, None):
            broken = copy.deepcopy(config)
            if value is None:
                broken['generators'][0]['parameters'].pop('offline')
            else:
                broken['generators'][0]['parameters']['offline'] = value
            with self.assertRaises(ValueError) as caught:
                matrix.check_models(broken)
            self.assertIn('offline', str(caught.exception))

    def test_the_shipped_configuration_keeps_every_local_model_offline(self):
        config = json.loads((ROOT / 'lab/config/narratives/matrix_local.json').read_text())
        local = [e for e in config['generators'] + config['judges'] if e.get('local')]
        self.assertTrue(local, 'the configuration should still have the Claude entries')
        for entry in local:
            self.assertIs(entry['parameters'].get('offline'), True, entry['id'])


class FleetSkipsLocalModels(unittest.TestCase):

    def test_local_entries_are_never_queued(self):
        from scripts import paper_probe_matrix as matrix
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            run.mkdir()
            local = {'family': 'claude', 'local': True, 'class': 'src.LLMexplaneability.claude_cli.ClaudeCLILLM',
                     'parameters': {'model': 'claude-x'}}
            config = {'slurm': {'tiers': ['s', 'm', 'l']}, 'generators': [{'id': 'claude-x', **local}],
                      'judges': [{'id': 'claude-x-judge', **local}], 'model_defaults': {}}
            (run / 'matrix.json').write_text(json.dumps({'configuration': config}))
            self.assertEqual(matrix.fleet_tasks([run]), [])
            self.assertEqual(matrix.fleet_tasks([run], tier='s'), [])


if __name__ == '__main__':
    unittest.main()
