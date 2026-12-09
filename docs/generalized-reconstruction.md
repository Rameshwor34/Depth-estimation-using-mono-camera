# Generalized Reconstruction: from Room to Scene/Object

## Room-specific assumptions today
- Shell/plane snapping via `estimate_room_shell` and `snap_depth_to_shell`
- Floor/ceiling/wall priors and background layers
- `reconstruct_room_surfaces` depends on room layout

## scene_mode abstraction
- `room`: current behavior, bit-exact
- `object`: object-centric, mask from stage1 detections, scale-normalized depth, no shell snapping, optional ground plane
- `open_scene`: no closed shell

Automatic fallback when room-layout confidence is low.

## Refactored functions
- `reconstruct_room_surfaces(..., scene_mode=)` dispatches by mode.
- New module `scene_mode.py` defines `SceneMode`.

## Backward compatibility
- Default `room`; existing tests and oracle outputs identical.

## API/UI
- `scene_mode` Form param in FastAPI; selector in Streamlit (future).

## Test plan
- Oracle tests for room mode; synthetic object-scene tests; edge cases; perf budget no regression.
