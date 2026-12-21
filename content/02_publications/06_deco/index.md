---
title: "DeCo: Training-Free Basis Maps for Depth Correction"
description: "A training free approach on correcting single-multi view depth models "
slug: deco
date: 2026-12-15
draft: false
image: image.png
tags:
    - Publications
comments: false
---

### Pre-print

**DeCo: Training-Free Basis Maps for Depth Correction**

*Ludvig Dillén, Sebastian Cavada, Mårten Wadenbäck, Anders Heyden, Michael Felsberg, Magnus Oskarsson, Viktor Larsson*

## Abstract 

Feed-forward models can now predict dense depth directly from images, either from a single image (monodepth) or multiple views (feed-forward reconstruction). While robust, the predicted depth maps are not always multi-view consistent. The common approach of correcting them with an affine transform per image is often insufficient as depth errors depend nonlinearly on depth and vary across image regions. Alternatives either refine the depth densely, with millions of parameters per image, or train a dedicated network to predict a low-dimensional depth basis. We show that such a basis can instead be extracted from off-the-shelf depth networks without any training. Since these networks typically predict log depth as a linear combination of the features entering their last layer, dimensionality reduction on these features yields a compact, spatially varying depth parameterization, which we call DeCo. We evaluate DeCo on depth completion using several monodepth models and integrate it into EPO, MP-SfM, and BLASt3R, improving depth accuracy with only a few parameters per image. The code is available at https://github.com/LudvigDillen/DeCo.