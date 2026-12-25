# Working in Chipiron

Follow applicable local instructions for execution budgets, approvals and
environment constraints.

- Identify the checkout, commit and relevant local edits. Distinguish the
  proposed code, merged code and installed package used by a run.
- Read [the contributor guide](CONTRIBUTING.md) and use
  [the testing guide](docs/testing.md) for selection and evidence. Start
  with the smallest check that can detect the failure. State exactly what
  ran, what passed and what remains unverified.
- Use the [Morpion glossary](GLOSSARY.md) for run counters, value evidence,
  comparison labels and policy terminology.
- For Morpion, use the [runtime map](docs/architecture/morpion_bootstrap_runtime_map.md)
  to locate the active caller, state owner, reader and recovery tests.
  Verify dated claims against the implementation at the relevant revision.
- Preserve run directories, frozen dependencies and experiment evidence.
  Check the [lifecycle](docs/morpion_run_lifecycle.md) for ordinary resume and
  the [fork contract](docs/research/morpion_quiescent_fork.md) for descendants.
  Keep scientific launches and migrations separate from code validation.
- Follow the [long-term architectural direction](docs/morpion_run_lifecycle.md#five-year-architectural-direction):
  preserve scientific knowledge and reproducibility while retiring obsolete
  software designs through recoverable history. Require a concrete need for
  compatibility bridges; do not build speculative backward compatibility.
- When a change affects an operator command, default or ownership contract,
  update its nearest guide in the same change. Link to the authoritative
  definition instead of duplicating settings or recording transient run status.

- At integration, verify the approved source, required checks and resulting main
  identity. Record the disposition of the PR, branch and any exceptional checkout.
  Retire only specifically authorized refs or paths after preservation and usage
  checks; a clean checkout alone does not establish that it is disposable.
