# VisionPilot Native Fusion Patch

`visionpilot-native-fusion.patch` is applied to the pinned VisionPilot commit during A100 setup.
It adds a C++ guidance reader and inserts confidence-weighted Alpamayo trajectory guidance at the
VisionPilot planning boundary. The patch is kept here instead of committing a copy of the upstream
VisionPilot repository.

The patched planner receives fused CTE, yaw, and curvature values. The original VisionPilot values,
the Alpamayo values, confidence, and effective blend weight remain available in the output CSV for
auditing.
