# Backbone Selection Guide

This note answers a practical question:

**If you want the best current upstream driving backbone for DriveNarrate++ Lite, what should you use?**

## Short answer

For this project, the recommended priority is:

1. `DiffusionDrive`
2. `VADv2`
3. `VAD v1`

## Why this order

### 1. DiffusionDrive

Use this if you want the strongest and most up-to-date planning substrate with released code.

Why:

- newer than VAD/VADv2
- same HUST/Horizon line, so conceptually close to the VAD family
- better fit if you want the paper to feel current in 2026
- still structured enough that extracting scene-level tokens is realistic

Use it when:

- you care most about freshness and performance
- you are willing to spend a bit more integration effort

### 2. VADv2

Use this if you want a very strong compromise between recency, stability, and integration effort.

Why:

- newer than VAD v1
- probabilistic planning is closer to modern end-to-end driving trends
- the repo already keeps VADv2 alongside VAD, which makes engineering easier

Use it when:

- you want something more current than VAD v1
- you want lower integration risk than jumping straight into a newer stack

### 3. VAD v1

Use this only if:

- the server environment is already fully prepared around it
- you need a quick compatibility baseline
- you want the easiest route to getting a first real cache built

Do **not** use it as the conceptual center of the paper.

## What not to do

Do not make the paper depend on the novelty of any backbone.

The backbone should be:

- a feature provider
- a planning substrate
- a baseline family

The paper contribution should remain:

- shared decision bottleneck
- CCL
- explanation-action faithfulness

## Engineering policy for this repo

The code should be written as:

- `extract_scene_features.py --backbone diffusiondrive`
- `extract_scene_features.py --backbone vadv2`
- `extract_scene_features.py --backbone vad`

not as:

- a VAD-only project

That way, switching substrates later does not require rewriting the DriveNarrate core model.
