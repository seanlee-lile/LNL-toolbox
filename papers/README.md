# Papers and reproduction evidence

Use `lnl papers list`, `lnl papers show <paper>`, and
`lnl papers config <paper> --profile <profile> --variant <variant> --path-only`
to inspect the current [Paper catalog](../src/lnl_toolbox/paper_catalog.json).
For recipe discovery use `lnl list experiments`. The catalog links original
publications and declares which implementations, configurations and variants
are exposed. This page records evidence and conditions that the catalog alone
cannot establish.

## What the labels mean

- **Implementation** says what the software implements.
- **Fidelity** says what the configuration intends to match: a smoke or
  engineering path, a paper-oriented interpretation, or a more specific
  paper or author-code protocol.
- **Availability** requires compatible data, environment and prerequisites now.
- **Numerical reproduction** requires a result under a documented protocol.
  A profile named `reproduction`, a successful Validate, or a single smoke
  does not establish it. Single runs do not reproduce multi-seed statistics.

No original paper PDFs are distributed here. Follow the primary-source URLs
in the catalog; for CDR see the [paper](https://openreview.net/forum?id=Eql5b1_hTE4)
and [author implementation](https://github.com/xiaoboxia/CDR). Paper access does
not by itself grant permission to redistribute PDFs, author code, weights or data.
The historical acquisition manifest is not the runtime Paper catalog.

## Method notes

- [DivideMix](dividemix/reproduction.md) — peer warmup, co-divide and paired selection.
- [DLD](dld/reproduction.md) — pretrained feature source and artifact-aware Resume.
- [Dual-T](dual-t/reproduction.md) — posterior/correction phases and evidence arms.
- [Importance Reweighting](importance-reweighting/reproduction.md) — KDE, KLIEP and source requirements.
- [LEND](lend/reproduction.md) — paper-equation and explicit author-release variants.
- [PCSE](pcse/reproduction.md) — supported classifier sources and statistics/ensemble contracts.
- [T-Revision](../docs/t-revision.md) — phase protocol, transition artifacts and Resume.
- [UPM](upm/reproduction.md) — two stages and validated consumer handoff.
- [VolMinNet](volminnet/reproduction.md) — joint classifier/transition and positive determinant contract.

**MentorNet:** the offline producer prepares features, then trains a
MentorArtifact; the Student consumes a compatible artifact. An eligible
configuration with noisy observations and clean training labels can prepare
a Teacher inside its own run directory if no artifact path is specified.
An explicit artifact remains supported. Use `lnl mentor status --recipe
<student-id>` and the help for `lnl mentor prepare` and `lnl mentor train`.
Distinguish a
source checkpoint, a prepared feature artifact, and the trained mentor artifact;
neither cross-domain use nor interchange between artifact formats is guaranteed.
The consumer verifies source and artifact identity. New MentorArtifacts use
a portable content hash; a verified legacy artifact keeps its legacy identity
so checkpoints bound to it are not silently reinterpreted.

**CAL and other external resources:** CAL requires the aligned external label
artifact; it is not simply a model checkpoint. Evaluation or identity use of
clean labels does not authorize their use as noisy-training supervision.
Likewise, a random frozen extractor is not a substitute for a paper-oriented
DLD source, and arbitrary weights are not a PCSE producer.
See [configuration and data contracts](../configs/README.md) for the common rules.

## Selected historical experiment records

These are **archived reports, not reruns or independent verifications**.
Paths below identify historical artifacts; they are not distributed or assumed
to exist in a new checkout. The retired
[historical ledger at `c9a3234`](https://github.com/seanlee-lile/LNL-toolbox/blob/c9a3234a03db7311c0dd70e6700ab5ae5971303a/papers/implement/paper-reproduction-progress.md)
is a source for these records, not a claim that that commit produced every run.
The current recipe IDs aid discovery, not attribution to the current YAML.
An exact run commit or realization not established by the record is unknown.

| Method / current lookup | Documented protocol | Reported result and boundary |
| --- | --- | --- |
| APL, `apl-cifar10-noise02-reproduction` and `apl-cifar10-noise04-reproduction` | CIFAR-10, symmetric 20% or 40%, NCE+RCE, seed 1, each 120 epochs. Both historical runs selected on clean test; the old 40% run used global/default_rng before the per-class legacy noise alignment. | 79.25% (epoch 113) and 66.61% (epoch 119). Test-selection leakage; neither verifies the aligned configuration or multi-seed result. 40% artifact locator: `artifacts/reproductions/20260726-144152/`; the exact 20% artifact was not independently recovered. |
| [GCE single-run record](implement/gce/result.md) | CIFAR-10 symmetric 20%, training/noise seed 1, 120 epochs, noisy-validation selection. | Clean test 88.41%, best epoch 51. The linked record preserves mapping hash, environment locator and the single-run claim boundary. |
| CDR, `cifar10-symmetric-cdr-reproduction` | CIFAR-10 symmetric 40%, ResNet-50, seed 1, noisy validation; 30 of 100 epochs. This older run used fixed-count noise, an older normalization/model stem and a different noise seed from the later aligned configuration. | Best epoch 18; noisy validation 16.32%, clean test 21.54%. Diagnostic only; do not resume it as the aligned recipe. Locator `artifacts/reproductions/20260728-125547/`. Later alignment used baseline `ccc9146`; that was not the run commit. The paper's 100-epoch and author code's 200-epoch budgets must not be conflated. |
| DSS, `dss-cifar10-symmetric05-reproduction` | CIFAR-10 symmetric 5%, seed 4, classwise legacy split, per-split transition sampling, 150 epochs, noisy-validation selection. Base DSS, not DSS+. | Best epoch 121, noisy validation 45.84%, clean test 88.50%, no test selection. Locator `artifacts/reproductions/dss-cifar10-sym05-seed4-managed/`. Earlier starts used an old installed package and lacked DSS component state; excluded. |
| MC-LDCE, `mc-ldce-cifar10-reproduction` | Historical CIFAR-10 run resumed after epoch 26 and stopped at 164/200. The ledger names `76fa4b6` as work baseline, not an independently verified run commit. Exact realization, selection and artifact digest not established here. | Train loss −79.0231, train accuracy 9.82%, clean test 10.06%; best *observed* test 15.65% at epoch 1 was not an accepted selection result. Archived as `result_valid=false`, not as a reproduction. Later equation/configuration alignment and lifecycle tests are separate evidence. |

For new published results record source commit and effective config, recipe
and variant, dataset and noise realization, seeds/fold, selection split and
metric, training budget, result artifact and retrieval status. Keep partial
and unsuccessful runs identifiable rather than relabeling them as completed.
