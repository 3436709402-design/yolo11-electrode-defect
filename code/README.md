# 代码

这里只放能跑的最小骨架，完整的工程等做到那一步再往里加。现在别指望它有多完整。

## 先把环境弄好

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

显卡是 4060 Laptop（8 GB），CUDA 12.x 配 PyTorch 2.x。显存不大，batch 别开太大，
1024 输入下 8 就差不多了，爆了就往下调。

## 训练

```bash
python train.py --data data/electrode.yaml --model yolo11n.pt --imgsz 1024 --epochs 100 --batch 8
```

数据配置长这样（Ultralytics 的格式）：

```yaml
path: ../datasets/electrode
train: images/train
val: images/val
names:
  0: scratch     # 划痕
  1: bubble      # 气泡
  2: bare_foil   # 漏箔
  3: peeling     # 掉料
  4: wrinkle     # 褶皱
  5: foreign     # 异物
```

我在 `train.py` 里固定了随机种子，还开了 `deterministic`，主要是为了结果能复现——
不然每次跑出来的数都不一样，写论文没法交代。

## 分块推理

大图不能直接缩到 640 送进去，0.2 mm 的缺陷会直接没。要切块：

```bash
python tile_infer.py --weights runs/detect/train/weights/best.pt --source samples/ --tile 1024 --overlap 128
```

里面干了三件事：按重叠滑窗切块、逐块推理、用 NMS 把跨块的重复框合掉。

跨块合并这块是重点。一条长划痕被切成两段，不合并的话数量就翻倍了，
指标看着没问题，实际系统里全是重复报警。

## 后面还要加的

- [ ] 数据合成脚本（纹理背景 + 参数化注入缺陷）
- [ ] 合成→实拍的跨域评测
- [ ] TensorRT 导出和延迟测试
- [ ] 一个能点得动的界面（PySide6）
