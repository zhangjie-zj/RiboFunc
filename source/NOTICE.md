# Upstream attribution and adaptation scope

The native SE/MR/LI reference follows methods and training parameterizations from
Savanna and layout/attention conventions from Vortex, both distributed in this
workspace's parent architecture/ directory under Apache License 2.0.

Upstream source headers include Copyright (c) 2024 Michael Poli and Eric Nguyen
(Savanna Hyena operators), and Copyright (c) 2024 Michael Poli (Vortex model).
Selected source paths and hashes are recorded in configs/source_manifest.json.
The upstream license text is preserved in docs/UPSTREAM_APACHE2.txt.

The RiboFunc_Evo2 reference changes device handling to CPU FP32, removes distributed
and inference caches, generates fresh modal time coordinates, uses a small DNA6
embedding and KO classification head, and stores convolution kernels in lag order.
Its projection grouping, RoPE representation, parameter names and initialization
are explicit task adaptations. It is not an official Evo2 reproduction or a
checkpoint-compatible drop-in replacement. No pretrained weights are included.

For this standalone distribution, the upstream license is in licenses/UPSTREAM_APACHE2.txt.
The original development source-manifest paths above describe historical provenance;
the bundle manifest records the exact vendored encoder hashes. Only frozen SH2 is used.
