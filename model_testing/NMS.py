import numpy as np


def apply_nms(boxes, scores, iou_threshold=0.5, score_threshold=0.0, max_output=0):
    boxes = np.array(boxes, dtype=float)
    scores = np.array(scores, dtype=float)

    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = np.hsplit(boxes, 4)

    widths = np.subtract(x2, x1)
    heights = np.subtract(y2, y1)
    areas = widths * heights
    valid = (scores >= score_threshold) & (widths > 0) & (heights > 0)
    candidates = np.where(valid)[0]

    if len(candidates) == 0:
        return []

    order = candidates[np.argsort(-scores[candidates], kind="stable")]


    keep = list()
    while len(order) > 0:
        best = order[0]
        keep.append(best)
        if max_output != 0 and len(keep) >= max_output:
            break
        rest = order[1:]
        if len(rest) == 0:
            break

        inter_x1 = np.maximum(x1[best], x1[rest])
        inter_y1 = np.maximum(y1[best], y1[rest])
        inter_x2 = np.maximum(x2[best], x2[rest])
        inter_y2 = np.maximum(y2[best], y2[rest])

        inter_w = np.maximum(0.0, inter_x2 - inter_x1)
        inter_h = np.maximum(0.0, inter_y2 - inter_y1)

        inter_area = inter_w * inter_h
        union_area = areas[best] + areas[rest] - inter_area
        iou = inter_area / union_area

        survive = iou <= iou_threshold
        order = rest[survive]

    return np.array(keep, dtype=np.int64)   