# Adaptive retrieval compute record

The first private free-tier T4 attempt ended before any reader calls or question outcomes. The locked dependencies installed over the notebook image's system packages. Transformers imported preinstalled TorchVision, which failed while registering `torchvision::nms` against the pinned PyTorch build and prevented Sentence Transformers from importing. This is a setup failure. Adaptive retrieval quality remains unmeasured.

The provider log reached about 258 elapsed seconds. Rounding up to five wall-clock minutes and charging both allocated T4s debits 600 GPU-seconds under the existing accounting convention. The account meter displayed 0.07 GPU hours used on December 10, 2026. The project had 1,920 GPU-seconds left before this attempt and had 1,320 afterward. The provider quota is a separate limit.

The [protocol](../../../docs/ADAPTIVE_RETRIEVAL_PROFILE.md) uses the locked dependencies in a fresh environment without system site packages. The earlier [ledger](../r12/compute_ledger.json) is preserved.

## Recovery reservation

The isolated CPU preflight completed with the locked package versions and passed a real embedding smoke check. Kaggle accepted a private recovery notebook with that stage mounted. The provider timeout is 660 wall seconds on two T4s, and the project has reserved all 1,320 remaining GPU-seconds. The reservation will be reconciled when the run reaches a terminal state.

[Compute ledger](compute_ledger.json)
