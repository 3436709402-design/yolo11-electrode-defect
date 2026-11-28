# 数据集

实验数据是三部分拼起来的：公开数据集打底、程序合成扩充、自己拍一点校验。
下面这些是我核实过、确实能下到的。

## 极片相关的（这才是重点）

### LIBAD

地址：https://huggingface.co/datasets/Evenrose/LIBAD

来自真实卷对卷产线的极片图像，双面可见光、高分辨率 X 射线、在线低分辨率 X 射线三路对齐采集。
`LIBAD.zip` 4.84 GB，另有 `splits.zip` 只有 100 KB。CC BY 4.0，配套论文 arXiv:2608.07958。

这是目前最贴题的一份公开数据——真实产线、极片、有标注。缺点是大，我建议先下 splits 看结构。

### CoatingVision

地址：https://doi.org/10.6084/m9.figshare.29260121.v1

电极涂布过程的缺陷图像，89.9 MB，CC BY 4.0，配一篇 *Scientific Data* 2026 年的数据论文。

体量小是它最大的优点。我打算先拿它把整条链路跑通，再考虑上 LIBAD。

## 通用的工业缺陷数据集

这些不是极片，但能用来预训练和看方法的泛化性。

| 数据集 | 内容 | 去哪找 |
|---|---|---|
| DAGM 2007 | 10 类弱对比纹理缺陷，灰度图 | Zenodo，搜 "Weakly Supervised Learning for Industrial Optical Inspection" |
| NEU-DET | 热轧带钢 6 类缺陷 | 东北大学发布，GitHub / Kaggle 有镜像 |
| GC10-DET | 金属表面 10 类缺陷 | GitHub 搜 "GC10-DET" |
| Roboflow Universe | 各种工业缺陷小数据集，能直接导 YOLO 格式 | https://universe.roboflow.com |
| Papers with Code | 按任务查数据集 | https://paperswithcode.com/datasets |

这里面我最看重 DAGM，原因很实在：它是灰度纹理图，跟极片那种"颗粒背景上找弱对比缺陷"的感觉最像。
NEU-DET 和 GC10-DET 主要拿来看方法换个场景还灵不灵。

## 用的时候注意四件事

**许可**。上面这些基本都是 CC BY 4.0 或类似条款，学术用没问题，但发表时得注明来源。
仓库里我只放地址，不放数据本体。

**格式不统一**。LIBAD 是多模态加异常检测标注，CoatingVision 是涂布缺陷图，
想转成 YOLO 的框标注，脚本都得自己写。

**域差异是真的存在**。灰度钢材图和彩色涂层差得很远，直接拿来预训练很容易负迁移。
所以我的做法是：公开数据只做预训练和跨库验证，最终指标还是报在"合成 + 实拍"上。

**指标千万别混着报**。合成集的数好看，实拍集的数难看，混在一起写就是凑数，老师一眼能看出来。

## 我打算这么用

- CoatingVision 先跑通：89.9 MB，解压就能训，用一天时间把流程验一遍；
- LIBAD 做扩展：取可见光子集，看模型在真实产线图上的表现，顺便量一下域差有多大；
- 公开数据只做预训练，极片上的指标还是靠自建的三源数据。

地址有更新我会往这里补。
