---
name: chipiron-handoff
description: "Prepare or reconcile a compact Chipiron handoff when work moves between maintainers, checkouts or sessions. Skip routine progress updates."
---

# Hand over one task

Answer in the conversation unless the user names an existing handoff to update.
Leave the checkout, evidence and remote state untouched during a read-only review.

1. Identify the receiving role and the decision they face. Verify the relevant
   checkout, branch, HEAD, tree and pending edits where accessible. Distinguish
   local work, merged source and the runtime that actually produced the evidence.
   Label anything known only from a prior report. Never infer a live run from a PR.
2. Compare the latest applicable receipt with the source, dependencies, scope and
   options it covers. Distinguish implemented, locally qualified, merged, published
   and scientifically activated behavior; each needs its own evidence. Link once.
   Preserve failures and superseded
   results in their original location. Report any mismatch and what it affects.
3. Give the next maintainer at most seven short lines in their working language.

- As of — date, task, owner and scope.
- Source — branch or PR, commit and tree, local changes if relevant.
- Runtime — installed identity or experiment generation when applicable.
- Verified — result, exact scope and receipt link.
- Open — one blocker or unanswered question, including conflicting evidence.
- Protected — active work, freezes and relevant authorization limits.
- Next — one action, its owner and the observable completion condition.

Omit irrelevant lines. Redact secrets. Keep machine-local paths out of public
PRs and issues; use local evidence links in the owner conversation when useful.
A recorded request to another person does not establish their acknowledgement.
On resumption, recheck mutable facts before acting. Reuse matching completed
evidence under `docs/testing.md`. This handoff grants no new permission.
