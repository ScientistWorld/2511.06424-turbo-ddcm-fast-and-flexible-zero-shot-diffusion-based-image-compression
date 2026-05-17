# Scientist Constraints

## Backbone

The backbone must be a fixed pretrained image-generation model used without
compression-specific training or fine-tuning. Swapping to another comparable
pretrained generative backbone is allowed if the artifact contract is preserved
and the compute cost is reported.

## Data

Evaluate on Kodak24 at 512 by 512 resolution. Do not train on Kodak24. If a
candidate introduces development-time tuning, it must use only the visible
train slice or separate data and then report the held-out test slice unchanged.

## Artifact Contract

Candidate methods must write a manifest and reconstruction images compatible
with `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and
`scripts/evaluate_test.sh`. The manifest must provide enough information to
measure BPP and round-trip neural function evaluations without importing the
candidate method code.

## Fixed Scoring Rules

- Optimize reconstruction fidelity at low bitrate.
- Preserve predictable bitrate accounting.
- Report machine-independent compute cost via NFE rather than wall-clock time.
- Do not fine-tune or train the shared backbone for compression.
- Do not alter the Kodak24 images, split definitions, or evaluator metrics when
  claiming an improvement.

## Compliance Checklist

- [ ] Uses a fixed pretrained generative backbone.
- [ ] Writes method outputs through the shared manifest interface.
- [ ] Evaluates on Kodak24 with the provided scripts.
- [ ] Reports BPP and NFE in evaluator-readable metadata.
- [ ] Does not train or fine-tune the backbone for compression.
