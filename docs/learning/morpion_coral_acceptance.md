# Coral acceptance in the combined actor qualification

C's Growth publication and prediction-origin membership corrections integrate
first, retaining Coral 0.2.0, followed by C's reconciliation of PR #170's validation
policy. A then adopts the exact verified merged main commit containing both and
prepares one installed **NORMAL + five targeted cases** qualification on the combined
actor source with public Coral 0.2.1, recording `full_qualification=false`.
This owner-approved scope supersedes the earlier actor FULL requirement. C's active
qualification prefix and the historical scientific environments are preserved.

## Explicit acceptance matrix

| Boundary | Evidence and required outcome |
| --- | --- |
| Exact installed producer/source, Coral 0.2.0 | Reuse C's applicable verified recovery and installed positive upgrade receipts. Do not claim they newly ran under P3. |
| Exact installed producer/source, Coral 0.2.1 | New native cold-recovery fixture plus existing installed continuation/checkpoint parity tests; independent actor weights, Adam, RNG and sampler recovery remain required. |
| Source bytes change from 0.2.0 to 0.2.1 or reverse | Native source admission rejects the mismatch. Unit fixtures use synthetic source variants in both directions; they do not represent two installed environments. |
| Same version, different Coral source fingerprint | Resume, fork and code-upgrade preview refuse; the recipe-transition source admission also refuses. Original parent bytes and producer metadata stay unchanged. |
| Retained installed Anemone 0.6 / Coral 0.2.0 to P3 / Coral 0.2.1 | Explicit Coral source refusal in both CLI preview and execution, with unchanged parent inventory, no child and no preparation stage. |
| Anemone 0.6 to 0.7 with Coral unchanged | Existing full positive graph/RNG/EMA/candidate weights/Adam/ancestor-independence assertions stay intact in the installed fixture. C's verified receipt supplies the applicable historical result. |

No production recovery guard, package map or scientific producer identity changes.
`lifecycle_metadata.source_identity` verifies source bytes; ordinary publication
and recovery retain native producer checks. The producer's `packages` field lists
Anemone, atomheart, valanga and Chipiron; Coral's version is not in that schema.
Its authenticated identity includes `coral_source_sha256`. `compatible_producer`
allows the declared Anemone version difference among recorded packages;
`fork_upgrade.transition` then checks source bytes, allowing changes only for
Chipiron and Anemone. Recipe transitions delegate to those same guards. A new
Coral migration remains unsupported and separately scoped. Version labels alone
are neither evidence of source equivalence nor a substitute for this contract.

## Test and evidence accounting

`tests/environments/test_morpion_coral_compatibility.py` contains ten cases:
one native matching recovery, four source-pair combinations, four
source-mismatch admission paths, and one actor consumer provenance check. The
native fixture creates only a small managed genesis in pytest's output directory;
its cold recovery performs no Growth, optimizer updates or supervisor launch.
The actor consumer fixture uses explicitly synthetic reader output and does not
claim to authenticate historical artifacts. Existing authenticated readiness
evidence retains its original source/observation/policy identities and is reused.

The installed fixture is now named
`test_morpion_code_upgrade.py::test_installed_060_to_070_enforces_dependency_boundary`.
Keep `MORPION_UPGRADE_BASELINE_PYTHON` pointing to the existing retained baseline.
It uses the original workload to produce a bounded fixture, authenticates the
committed descriptor and payload closure. The existing workload additionally
reports actual Coral version/fingerprint as test evidence, separately from the
scientific producer. The baseline report's fingerprint must equal the authenticated
producer's `coral_source_sha256`; the target fingerprint is computed from its
actual installed source. No old producer metadata is rewritten.

Only the known 0.2.0-to-0.2.1 pair takes the rejection branch. It verifies all
other producer/decoder fields and unrelated dependencies match before requiring
exit 2 and the exact message:

```text
Installed coral source differs.
```

It does not accept an unrelated exception, unset the baseline, or introduce a
skip/xfail for that pair. The existing missing-baseline skip remains outside the
authoritative installed gate, whose runner must require the baseline to exist.
Matching-version input still executes every prior positive preservation assertion.

JUnit property `coral_acceptance` and retained `coral-acceptance.json` distinguish
`unsupported_coral_020_to_021_refused` from
`same_coral_anemone_060_to_070_preserved`. The report binds the original producer,
target package identities and both Coral runtime fingerprints/versions. Final P3 reporting
must require the rejection outcome for its known baseline and account for it as
a passed negative acceptance, separately from reused historical positive evidence.
No scientific run, migration or training result is implied by either fixture.

The owner-run installed NORMAL + targeted qualification must include the renamed
integration node and all ten new standard cases, use independent collection and
preserve the original static, branch/subprocess coverage, integration and recovery
gates. Use the shared profile/manifest selection and exact five add-backs in
[actor qualification](morpion_actor_qualification.md). It must bind the final commit,
tree, installed wheel and all package-member hashes. Reuse the seven completed
actor focused/readiness receipts; unchanged synthetic learning is not repeated
as a separate gate. Required regular tests still execute once in NORMAL.

These are prepared checks until their completed external receipt is reviewed.
No additional environment or legacy producer installation is required to exercise
this matrix. The final candidate prefix is prepared only after C releases its
verified merged main and the exact final source is fixed.
