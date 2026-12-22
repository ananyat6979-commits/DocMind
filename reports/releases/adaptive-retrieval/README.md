# Adaptive retrieval compute record

The first private free-tier T4 attempt ended before any reader calls or question outcomes. The locked dependencies installed over the notebook image's system packages. Transformers imported preinstalled TorchVision, which failed while registering `torchvision::nms` against the pinned PyTorch build and prevented Sentence Transformers from importing. This is a setup failure. Adaptive retrieval quality remains unmeasured.

The provider log reached about 258 elapsed seconds. Rounding up to five wall-clock minutes and charging both allocated T4s debits 600 GPU-seconds under the existing accounting convention. The account meter displayed 0.07 GPU hours used on December 10, 2026. The project had 1,920 GPU-seconds left before this attempt and had 1,320 afterward. The provider quota is a separate limit.

The [protocol](../../../docs/ADAPTIVE_RETRIEVAL_PROFILE.md) uses the locked dependencies in a fresh environment without system site packages. The earlier [ledger](../r12/compute_ledger.json) is preserved.

## Recovery setup timeout

The isolated CPU stage passed its embedding smoke check. The private T4 recovery mounted that stage, then stopped when the pre-inference import and device check exceeded its 55-second timeout. The traceback identifies the timed subprocess. It does not identify which import or device operation consumed the time. The run made zero reader calls and produced no question outcomes.

The launcher ran for 57.398 seconds. The provider log continued to 64.726 seconds, and the provider quota recorded 65.456 seconds. The project charges 240 GPU-seconds by rounding the provider duration up to two wall minutes and counting both allocated devices. The reservation is closed, leaving 1,080 GPU-seconds under the existing cap.

## CPU archive preparation

The first archive job exceeded its 780-second packaging timeout while reading the mounted dependency and model directories. It saved a partial archive without a verification manifest. That output is excluded from GPU recovery.

The replacement CPU job built a 14.26 GB archive from the frozen dependencies and pinned model snapshots on local scratch. The CPU embedding check and the dependency import check after extraction both passed. Both CPU jobs used zero GPU time.

## Verified archive recovery

Kaggle accepted the private recovery with a 540-second hard timeout on two T4s. The launcher streams the archive into local scratch and verifies the SHA-256 digest before importing the runtime. The archive staged in 105.688 seconds and the isolated runtime passed the FP16 device check. The pinned reader reached generation.

### Timing pilot outcome

The first 512-token timing pilot recorded 20 arm rows across ten questions and 19 reader calls. The last adaptive attempt timed out. Its paired single-call attempt was left unserved. The run exited before freezing a held-out cohort or starting the reserved 1024-token timing pilot.

| Arm | Scheduled | Completed | Format failure | Timeout | Unserved | Truncations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single call | 10 | 5 | 4 | 0 | 1 | 0 |
| Adaptive | 10 | 4 | 5 | 1 | 0 | 2 |

Truncation counts can overlap the outcome categories. Both arms returned a completed result on three timing questions. The recorded attempts contain zero follow-up searches. Timing rows were excluded from accuracy scoring. The adaptive retrieval effect remains unmeasured.

The launcher exited after 495.825 seconds. The provider log reached 503.371 seconds and the account meter increased by 504.139 seconds. The project rounds this to nine wall minutes and charges both T4s, for 1,080 GPU-seconds. The final compute ledger is 21,600 of 21,600 GPU-seconds, with zero reserved and zero remaining. All compute was free.

[Aggregate timing diagnostics](timing_pilot_outcome.json)

[Compute ledger](compute_ledger.json)
