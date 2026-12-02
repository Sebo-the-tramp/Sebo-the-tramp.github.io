---
title: An interactive overview of Feed-Forward 3D metrics
description: Explore how precision, recall, and F-score respond to missing geometry and distance thresholds.
date: 2026-12-02
draft: false
comments: false
---

A reconstruction can be accurate where it has points and still miss large parts of a scene. This notebook starts with three metrics that help distinguish those cases.

## Precision, recall, and F-score

- **Precision** is the fraction of reconstructed points whose nearest reference point is closer than the distance threshold.
- **Recall** is the fraction of reference points whose nearest reconstructed point is closer than the same threshold.
- **F-score** is the harmonic mean of precision and recall. It is zero when both are zero.

The example uses a synthetic 2D point cloud to show the same nearest-neighbor calculation used in 3D. Try removing part of the prediction, then raise the distance threshold and watch both scores change.

{{< reconstruction-metrics >}}

When comparing scores across papers, check the alignment, sampling, distance threshold, and units. For a concrete benchmark protocol, see the [Tanks and Temples evaluation tutorial](https://www.tanksandtemples.org/tutorial/).
