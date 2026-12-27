# Working in Chipiron

Follow applicable local execution and permission policy. Identify the checkout,
revision and relevant edits; distinguish source changes from the package used by a run.

- Start with the actual caller and nearest regression. Use [CONTRIBUTING.md](CONTRIBUTING.md)
  and [docs/testing.md](docs/testing.md) for checks. Implement one observable behavior
  through the existing interface before expanding the change.
- For a difficult regression, consult [diagnosis](.agents/skills/chipiron-diagnose/SKILL.md).
  For a consequential ownership or recovery choice, consult
  [design](.agents/skills/chipiron-design/SKILL.md). Skip these workflows when their
  additional guidance is unnecessary; they do not add permission requirements.
- Use [GLOSSARY.md](GLOSSARY.md) for scientific terms and the
  [runtime map](docs/architecture/morpion_bootstrap_runtime_map.md) to find owners,
  readers and recovery tests. Verify dated claims against the implementation.
- Preserve historical runs, dependencies and evidence. Use the
  [lifecycle](docs/morpion_run_lifecycle.md) for resume and the
  [fork contract](docs/research/morpion_quiescent_fork.md) for descendants.
  Keep scientific execution and migration separate from code validation.
- Preserve learning objectives, evaluator/EMA meaning, candidate optimizer states,
  RNG continuation and resource ownership unless the task explicitly changes them.
  Test ordinary operation and the affected interruption/refusal boundary.
- Follow the [architectural direction](docs/morpion_run_lifecycle.md#five-year-architectural-direction):
  preserve knowledge and reproducibility while retiring obsolete designs through
  recoverable history. Require a named consumer for compatibility bridges.
- Update the nearest guide when an operator command, default or ownership contract
  changes. Link authoritative definitions; keep transient status out of repository docs.
- Report the outcome, source, checks and any remaining gate in one concise handoff.
  At authorized integration, verify the resulting default identity and the disposition
  of this task's PR/branch/worktree. Retire only authorized targets after preservation
  and usage checks. Do not invent a whole-workspace cleanup gate for routine changes.

## Efficient validation

- Assign one CI owner per integration. Use one native completion wait (for example,
  `gh run watch` with output retained in a file); other agents use that owner's
  receipt. Avoid repeated model polling and duplicate watchers.
- Read failed steps and the final identity/check summary once. Reopen successful
  logs only for a specific unresolved question. Reuse existing evidence when its
  source, dependencies, selection and execution mode match; retain its original scope.
- Run the local check that distinguishes the change, then use authorized hosted CI
  for qualification. Do not repeat the whole suite locally and remotely merely
  for reassurance. Rerun when a change, failure or evidence gap justifies it.
- Report meaningful findings, blockers and the final result concisely. Authorization
  persists within the agreed task; do not request it again between authorized steps.
