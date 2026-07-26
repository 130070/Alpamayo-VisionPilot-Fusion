# VisionPilot Native Fusion Patch

`visionpilot-native-fusion.patch` is applied to the pinned VisionPilot commit during A100 setup.
It adds a C++ guidance reader and a hand-written `12 -> 16 -> 3` neural-gate forward pass at the
VisionPilot planning boundary. `visionpilot-native-fusion-v3.patch` is retained so the deployment
script can safely migrate an existing v3 checkout before applying v4. The patches are kept here
instead of committing a copy of the upstream VisionPilot repository.

The patched planner receives independently fused CTE, yaw, and curvature values. The original
VisionPilot values, Alpamayo values, all twelve gate inputs, and three component weights remain
available in the output CSV. When no neural model is supplied, the v3 confidence gate is preserved.
