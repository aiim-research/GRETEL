"""Claude backend for the LLM contract (system, prompt) -> text, through the Claude Code CLI (`claude -p`).

It serves the cross design of Recourse (docs/narratives/PLAN_CROSS_JUDGE.md): a frontier narrator (Claude
Opus) judged by the matrix's open judges, and a frontier judge (Claude Fable) over the open narrators. The
probes send it the same (system, prompt) pairs as every other backend, so a Claude cell differs from a local
one only in the model.

Each call is one `claude -p` process started in an empty temporary directory outside any repository, with
the probe's system prompt in place of Claude Code's own (--system-prompt), no tools (--tools ""), no user,
project or local settings (--setting-sources ""), no MCP servers and no saved session. What the model
receives is then the system prompt, the prompt, and a fixed preamble of about 900 tokens that the CLI adds
about its environment (shell, temporary files); checked on 17 December 2026 that it carries no user
instructions, memory or project file. Sampling cannot be set through the CLI: no temperature, top_p or
seed. The effort level is set (--effort).

Answers are cached on disk, one JSON file per call, keyed by the model, the effort, the system prompt, the
prompt and the seed the probe asked for. The seed is not sent to the model, it only keeps apart two samples
of one prompt that the probe wants distinct (the identity test of Consistency). A run that finds every
answer in the cache makes no call, so scripts/narr_claude_fill.py can answer a run's prompts in parallel
before the matrix replays it, and a rerun reproduces the same records. With offline true a missing answer
is an error instead of a call.

Parameters (hashed into the component name like any other):
- model: the CLI's model id, e.g. "claude-opus-5-5"
- effort: low, medium, high, xhigh or max
- cache_dir: the answers' directory; "~" is expanded, so one string works on every machine
- jobs: calls at once in explain_many
- timeout, retries, retry_sleep: one call's limit in seconds and its retries
- offline: only read the cache
The other parameters of the matrix's model_defaults (engine, temperature, ...) do not apply and are ignored.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from src.core.llm_base import LLM

EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')

# Rodrigo's hard rule: a run of this backend may never cost the company money on top of his subscription.
# The calls go through the CLI's stored credentials (no ANTHROPIC_API_KEY, no apiKeyHelper), so they spend
# the plan's usage and nothing else, and reaching its limit fails the call instead of billing extra. If a
# message about credit, billing or a usage limit does come back, the run stops at once instead of retrying:
# retrying would at best waste the wait and at worst keep spending something nobody approved.
BILLING = ('credit balance', 'billing', 'overage', 'extra usage', 'usage limit', 'rate limit', 'quota',
           'payment', 'insufficient')


class BillingStop(RuntimeError):
    """A refusal about credit, billing or a usage limit: never retried, and it stops a batch."""


class NotCached(RuntimeError):
    """Offline, and this prompt has no answer in the cache. In a batch it marks that prompt alone."""


def _billing_refusal(message):
    return any(word in str(message).lower() for word in BILLING)


def cache_key(model, effort, system, prompt, seed=None):
    return hashlib.sha256(json.dumps([model, effort, system, prompt, seed]).encode()).hexdigest()


def cache_path(cache_dir, model, key):
    return Path(os.path.expanduser(cache_dir)) / model / key[:2] / (key + '.json')


def read_cached(cache_dir, model, effort, system, prompt, seed=None):
    path = cache_path(cache_dir, model, cache_key(model, effort, system, prompt, seed))
    if path.exists():
        return json.loads(path.read_text())
    return None


def call_cli(model, effort, system, prompt, timeout=1800, executable='claude'):
    """One isolated call; returns the CLI's JSON result. Raises on a failed call."""
    neutral = tempfile.mkdtemp(prefix='claude-cli-')
    try:
        command = [executable, '-p', '--model', model, '--effort', effort, '--system-prompt', system,
                   '--tools', '', '--setting-sources', '', '--strict-mcp-config', '--no-session-persistence',
                   '--output-format', 'json']
        done = subprocess.run(command, input=prompt, cwd=neutral, capture_output=True, text=True, timeout=timeout)
        try:
            result = json.loads(done.stdout)
        except ValueError:
            raise RuntimeError(f'claude -p exited {done.returncode} without a JSON result: '
                               f'{(done.stderr or done.stdout)[-500:]}')
        if done.returncode != 0 or result.get('is_error') or result.get('subtype') != 'success':
            message = (f'claude -p failed ({result.get("subtype")}, {result.get("api_error_status")}): '
                       f'{str(result.get("result"))[:500]}')
            raise (BillingStop if _billing_refusal(message) else RuntimeError)(message)
        return result
    finally:
        shutil.rmtree(neutral, ignore_errors=True)


def ask(model, effort, system, prompt, seed=None, cache_dir='~/claude-cache', offline=False, timeout=1800,
        retries=3, retry_sleep=30, executable='claude'):
    """The answer text, from the cache or from one call that is then cached."""
    key = cache_key(model, effort, system, prompt, seed)
    path = cache_path(cache_dir, model, key)
    if path.exists():
        return json.loads(path.read_text())['result']
    if offline:
        raise NotCached(f'No cached answer for {model} ({key[:12]}) and offline is set')
    last = None
    for attempt in range(retries + 1):
        try:
            result = call_cli(model, effort, system, prompt, timeout, executable)
            break
        except BillingStop:
            raise
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            last = exc
            if attempt < retries:
                time.sleep(retry_sleep * (attempt + 1))
    else:
        raise RuntimeError(f'claude -p {model}: {retries + 1} attempts failed') from last
    record = {'model': model, 'effort': effort, 'seed': seed, 'key': key,
              'system_sha256': hashlib.sha256(system.encode()).hexdigest(),
              'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
              'time': datetime.now(timezone.utc).isoformat(), 'result': result['result'],
              'model_usage': result.get('modelUsage'), 'usage': result.get('usage'),
              'session_id': result.get('session_id'), 'duration_ms': result.get('duration_ms')}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp' + str(os.getpid()))
    temporary.write_text(json.dumps(record, indent=1))
    os.replace(temporary, path)
    return record['result']


class ClaudeCLILLM(LLM):

    def check_configuration(self):
        super().check_configuration()
        p = self.local_config['parameters']
        if 'model' not in p:
            raise ValueError('ClaudeCLILLM needs a "model" parameter (a claude -p model id)')
        p.setdefault('effort', 'high')
        if p['effort'] not in EFFORTS:
            raise ValueError(f'effort must be one of {EFFORTS}')
        p.setdefault('cache_dir', '~/projects/gretel-data/narratives/claude-cache')
        p.setdefault('jobs', 6)
        p.setdefault('timeout', 1800)
        p.setdefault('retries', 3)
        p.setdefault('retry_sleep', 30)
        p.setdefault('offline', False)

    def init(self):
        super().init()
        p = self.local_config['parameters']
        self.options = {key: p[key] for key in ('cache_dir', 'offline', 'timeout', 'retries', 'retry_sleep')}
        self.model, self.effort, self.jobs = p['model'], p['effort'], p['jobs']
        if not p['offline'] and shutil.which('claude') is None:
            raise SystemExit('ClaudeCLILLM needs the claude CLI on PATH (or offline true with a filled cache)')

    def explain_counterfactual(self, system, prompt):
        return ask(self.model, self.effort, system, prompt, None, **self.options)

    def explain_many(self, pairs, seeds=None):
        """One answer per (system, prompt), in order, up to `jobs` calls at once. A seed only selects the
        cache entry (see the module's docstring); with seeds None every prompt uses the default entry."""
        seeds = [None] * len(pairs) if seeds is None else list(seeds)
        if len(seeds) != len(pairs):
            raise ValueError('One seed per prompt')
        # The probe's base seed is the default sample: seed 0 and None are one entry.
        seeds = [None if not seed else seed for seed in seeds]
        def answer(item):
            (system, prompt), seed = item
            try:
                return ask(self.model, self.effort, system, prompt, seed, **self.options)
            except NotCached:
                # Not a failure of the batch: this prompt was not filled. None makes call_many record a
                # model_error for it alone, so the prompts that are filled keep their answers. A partial fill
                # is the normal case here (Recourse reads one direction of one arm, and that is all we pay
                # for), and whoever reads the records sees exactly which cells have no narrative.
                return None
        with ThreadPoolExecutor(max(1, min(self.jobs, len(pairs)))) as pool:
            return list(pool.map(answer, zip(pairs, seeds)))
