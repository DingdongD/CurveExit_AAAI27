# CurveExit and FPSBench: Experimental Results

[Full appendix (PDF)](appendix.pdf) · Figures 5–13 from the original experiments.

## Sampling comparison

![Eight FPS methods on ModelNet40 objects and an S3DIS hallway](figures/sampling-comparison.png)

**Figure 13.** ModelNet40 objects (1,024 to 128 points) and an S3DIS hallway
(8,192 to 512). Orange marks samples shared with vanilla FPS, blue marks
method-only samples, and red rings mark missed vanilla samples.

## Sampling fidelity

![Distributions of sampled x, y and z coordinates across six workloads](figures/centroid-distributions.png)

**Figure 5.** Sampled coordinate distributions along each axis for object
and scene point clouds.

![S3DIS overlap loss by input size and FPS method](figures/sampling-overlap.png)

**Figure 6.** Coordinate-aware overlap loss relative to vanilla FPS on
S3DIS scenes from 1K to 1M points. Lower is better.

![Overlap loss on S3DIS and ScanNet under different initial centroids](figures/seed-robustness.png)

**Figure 8.** Overlap loss across six starting centroids per scene, with
three scenes per dataset and 4,096 samples per run.

## Downstream quality

![Relative metric loss for 15 classification and segmentation evaluations](figures/downstream-quality.png)

**Figure 7.** Relative loss in classification accuracy or segmentation
mIoU compared with vanilla FPS. Positive values indicate lower scores.

## Operator performance

![CUDA latency by stage at three sampling budgets](figures/cuda-stages.png)

**Figure 9.** CUDA runtime by stage on a 201,841-point S3DIS room at
512, 4,096 and one quarter of the input points. Each bar shows one profiled run.

![CPU and GPU speedup matrices for three S3DIS rooms and three sampling budgets](figures/s3dis-speedups.png)

**Figure 10.** Speedup over vanilla FPS on CPU (left) and GPU (right).
Each column pairs the input size with the number of sampled points.

![CPU and GPU latency curves as the sampling ratio increases](figures/sampling-ratio-latency.png)

**Figure 11.** Mean FPS latency in seconds as the sampling ratio increases
from 10% to 80% on the same 201,841-point S3DIS room.

## Interval pruning

![Retained points for Hilbert and Morton ordering on an object and a room](figures/retained-intervals.png)

**Figure 12.** Hilbert (left) and Morton (right) on ModelNet40 (top) and
S3DIS (bottom). Each percentage is the fraction of points retained in
one iteration, not an average over the full run.
