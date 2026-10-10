from dataclasses import dataclass


REFERENCE_WIDTH = 640
REFERENCE_HEIGHT = 480

# Verify these values against the NYU toolbox camera_params.m before deployment.
DEFAULT_FX = 518.8579
DEFAULT_FY = 519.4696
DEFAULT_CX = 325.5824
DEFAULT_CY = 253.7362

# Kept at one so measurements use ZoeDepth's raw metric output by default.
scale_factor = 1.0


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def scaled_intrinsics(
    width: int,
    height: int,
    fx: float = DEFAULT_FX,
    fy: float = DEFAULT_FY,
    cx: float = DEFAULT_CX,
    cy: float = DEFAULT_CY,
) -> Intrinsics:
    width_ratio = width / REFERENCE_WIDTH
    height_ratio = height / REFERENCE_HEIGHT
    return Intrinsics(
        fx=fx * width_ratio,
        fy=fy * height_ratio,
        cx=cx * width_ratio,
        cy=cy * height_ratio,
    )
