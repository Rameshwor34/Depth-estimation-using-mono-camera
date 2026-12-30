"""Compare anchoring on cached full fusion or live ten-view hybrid predictions."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from app.hifi.adaptive import adaptive_range, anchor_range, boundary_fusion, detail_range, hybrid_range, restore_edges
from .depth_metrics import DepthEvalConfig, evaluate, valid_mask
from .erp import resize_range


def paired_scores(fields, gt, *, fine=False):
    grids = {name: resize_range(depth, *gt.shape) for name, depth in fields.items()}
    mask = np.logical_and.reduce([valid_mask(gt, p, DepthEvalConfig()) for p in grids.values()])
    if not mask.any():
        raise ValueError("No shared valid pixels")
    for name, pred in grids.items():
        m = evaluate(pred, gt, extra_mask=mask)
        raw = np.mean(abs(pred[mask].astype(float) / gt[mask] - 1))
        row = [name, m["abs_rel"], m["abs_rel_area"], raw, m["edge_f1"], mask.sum()]
        if fine:
            strict = evaluate(pred, gt, DepthEvalConfig(edge_tolerance_px=1), extra_mask=mask)
            row.extend([m["edge_precision"], m["edge_recall"], strict["edge_f1"]])
        yield row


def clean(depth, coverage):
    from app.hifi.cleanup import bilateral_normal_filter, regularise_planes, remove_spikes
    depth, _ = remove_spikes(depth.copy())
    depth, _ = bilateral_normal_filter(depth, coverage)
    return regularise_planes(depth, coverage)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--live", action="store_true", help="Run ten MoGe-2 views on every tenth scene")
    parser.add_argument("--fine", action="store_true", help="Include precision, recall and one-pixel edge F1")
    parser.add_argument("--offset", type=int, choices=range(10), default=5,
                        help="Zero-based starting row for the live stride of ten")
    parser.add_argument("--restore", action="store_true", help="Test post-cleanup edge restoration")
    parser.add_argument("--ablation", action="store_true", help="Compare restoration strengths on tuning data")
    args = parser.parse_args()
    if args.ablation and not args.restore:
        parser.error("--ablation requires --restore")
    if args.restore and not args.live:
        parser.error("--restore requires --live")
    cv2.setNumThreads(2)
    if args.live:
        from app.hifi.depth_models import moge2_fn
        from app.hifi.inputs import prepare
        predict = moge2_fn(105)
    with (args.results / "dap/per_sample.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    header = ["scene", "method", "abs_rel", "area_abs_rel", "raw_abs_rel", "edge_f1", "valid_px"]
    if args.fine:
        header.extend(["edge_precision", "edge_recall", "edge_f1_1px"])
    writer.writerow(header)
    for row in (rows[args.offset::10] if args.live else rows):
        name = row["id"]
        path = args.data / name
        key = name.replace("/", "__").replace(".png", ".npz")
        gt = cv2.imread(str(path.with_name("depth.png")), -1).astype(np.float32) * .001
        with np.load(args.results / "dap/preds" / key) as archive:
            prior = archive["range"]
        if args.live:
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            pano = prepare(rgb)
            global_depth, _ = adaptive_range(1 / prior, pano.rgb, 1536, 768)
            local, info = hybrid_range(pano.rgb, pano.coverage, 1 / prior, predict,
                                       1536, 768, 518, 105, pano.gravity_rotation)
            if info["views"] != 10:
                raise RuntimeError(f"Unexpected view count for {name}")
            detail, reference = detail_range(global_depth, local, return_reference=True)
            if args.restore:
                c = clean(detail, pano.coverage)
                restored = restore_edges(c, reference)
                if args.ablation:
                    fields = {"detail": c, "uncentered": c * (reference / c) ** .75,
                              "weak": c * (restored / c) ** (.35 / .75),
                              "medium": c * (restored / c) ** (.55 / .75), "fine": restored}
                else:
                    fields = {"hybrid": clean(local, pano.coverage), "detail": c, "fine": restored}
            else:
                fields = {"adaptive": global_depth, "hybrid": local,
                          "anchored": anchor_range(global_depth, local), "detail": detail}
                fields = {k: clean(v, pano.coverage) for k, v in fields.items()}
        else:
            with np.load(args.results / "ours/preds" / key) as archive:
                local = boundary_fusion(prior, archive["range"])
            base = resize_range(prior, *local.shape)
            fields = {"boundary": local, "anchored_boundary": anchor_range(base, local),
                      "detail_boundary": detail_range(base, local)}
        for values in paired_scores(fields, gt, fine=args.fine):
            writer.writerow([name.split("/")[1], *values])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
