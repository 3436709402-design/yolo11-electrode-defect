# -*- coding: utf-8 -*-
"""分块推理骨架：滑窗切块 -> 逐块检测 -> 跨块合并

用法:
    python tile_infer.py --weights best.pt --source samples/ --tile 1024 --overlap 128
"""
import argparse
import os

import cv2
import numpy as np
from ultralytics import YOLO


def sliding_tiles(h, w, tile, overlap):
    """生成带重叠的滑窗坐标，保证覆盖整幅图"""
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    return [(x, y) for y in ys for x in xs]


def nms(boxes, scores, iou_thres=0.5):
    """简单 NMS，用于合并跨块重复框"""
    if not len(boxes):
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def infer_image(model, img, tile=1024, overlap=128, conf=0.25):
    h, w = img.shape[:2]
    boxes, scores, classes = [], [], []
    for x, y in sliding_tiles(h, w, tile, overlap):
        patch = img[y:y + tile, x:x + tile]
        res = model.predict(patch, imgsz=tile, conf=conf, verbose=False)[0]
        for b in res.boxes:
            xyxy = b.xyxy[0].cpu().numpy()
            boxes.append([xyxy[0] + x, xyxy[1] + y, xyxy[2] + x, xyxy[3] + y])
            scores.append(float(b.conf[0]))
            classes.append(int(b.cls[0]))
    keep = nms(boxes, scores)
    return [(boxes[i], scores[i], classes[i]) for i in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(args.weights)
    files = [f for f in os.listdir(args.source) if f.lower().endswith((".jpg", ".png", ".bmp"))]
    for name in files:
        img = cv2.imread(os.path.join(args.source, name))
        dets = infer_image(model, img, args.tile, args.overlap, args.conf)
        print("%s: %d defects" % (name, len(dets)))


if __name__ == "__main__":
    main()
