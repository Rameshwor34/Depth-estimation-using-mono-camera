# Single-image object size estimation

Run the pipeline on one image:

```bash
python TempModels/run.py --input path/to/image.jpg --out outputs/
```

Or process a folder:

```bash
python TempModels/run.py --input path/to/images/ --out outputs/
```

The pipeline uses the existing `models.zoedepth_wrapper` for ZoeDepth metric
depth and Ultralytics YOLO segmentation for object masks. If no YOLO `.pt`
file exists in the project, Ultralytics downloads `yolov8m-seg.pt` on first use.

ZoeD_N was fine-tuned on NYU, so results on NYU-like images will look
optimistic. Object sizes depend directly on depth accuracy: a 10% depth error
produces approximately a 10% size error. No scale calibration, reference
objects, or correction factors are applied; `config.py` keeps `scale_factor =
1.0` for future use and leaves it disabled by default.
