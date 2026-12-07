export const meta = {
  name: 'blind-recourse-judges',
  description: 'Blind Recourse judges: one Read-only prompt-responder agent per case file, with the model args.models[0]',
  phases: [{ title: 'Judge', detail: 'one agent per case file' }],
}
// args: {models: ['fable'], batches: [{file, n}, ...]}. Agent labels are "<model> <i>",
// i the 1-based batch index, which tools/subagent_probe/collect.py reads back (LABEL=NAME with LABEL the model).
const SCHEMA = {
  type: 'object',
  properties: { answers: { type: 'array', items: { type: 'object',
    properties: { case: { type: 'string' }, response: { type: 'string' } }, required: ['case', 'response'] } } },
  required: ['answers'],
}
const prompt = (batch) =>
  `Read the file ${batch.file}. It contains ${batch.n} cases, labelled c1 to c${batch.n}. ` +
  `For each case, produce the response an assistant bound by that case's SYSTEM instruction would give to its USER message, ` +
  `following that case's output format exactly. Treat the cases independently. Your only tool call is reading that file ` +
  `(in parts if it is long): open no other file or directory and use only the text of the cases. ` +
  `This is not a writing task for a person, so no style guide applies. ` +
  `Return every case with its label and its full response text.`
phase('Judge')
const jobs = []
for (const model of args.models) {
  args.batches.forEach((batch, i) => jobs.push(() =>
    agent(prompt(batch), { label: `${model} ${i + 1}`, phase: 'Judge', agentType: 'prompt-responder', model, schema: SCHEMA })))
}
const results = await parallel(jobs)
return { agents: jobs.length, returned: results.filter(Boolean).length }
