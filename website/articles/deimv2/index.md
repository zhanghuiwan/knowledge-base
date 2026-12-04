---
title: "DEIMv2：从 DINOv3 特征到实时 DETR 的完整架构与维度解析"
description: "以 DEIMv2-X 为主线，从输入图片、DINOv3 与 STA、多尺度 Encoder、Anchor 与 Query Selection、Denoising Query、Transformer Decoder、FDR、MAL、FGL/DDF，到训练、反向传播、推理、实验和部署，逐层追踪真实 Tensor Shape 并核对官方源码。"
---

# DEIMv2：从 DINOv3 特征到实时 DETR 的完整架构与维度解析

## 阅读说明

本文介绍的是 **Real-Time Object Detection Meets DINOv3（DEIMv2）**。写作方式按照完整拆解 DETR-R50 的技术文章组织：不只介绍模块名称，而是从一张图片进入模型开始，沿着官方实现逐层追踪 Tensor Shape，解释每个模块为什么存在、具体执行什么计算，以及训练时梯度如何流动。

为了让维度变化可以直接计算，全文采用以下主线：

- 主模型：官方最大规格 DEIMv2-X。
- 输入图片：$640\times640$。
- Batch Size：$B$；单张图片推导时令 $B=1$。
- Backbone：DINOv3 ViT-Small+/16。
- 检测类别：以 COCO 的 80 类为例。
- CNN 特征统一使用 $[B,C,H,W]$。
- Transformer 序列优先使用 $[B,N,D]$。
- $N$ 表示 Token 或 Query 数量，$D$ 表示每个 Token 的隐藏维度。

本文会区分三类信息：

1. **论文设计**：作者在论文中提出的动机、方法和实验结论。
2. **官方实现**：DEIMv2 GitHub 仓库中实际执行的模块、配置和前向路径。
3. **分析推导**：根据论文、配置和源码推导出的 Tensor Shape、计算过程及适用性判断。

### 资料版本

为避免把论文、GitHub 配置和 Hugging Face 模型卡中不同时间的参数混在一起，本文固定以下资料版本：

| 资料 | 本文采用的版本 |
|---|---|
| 论文 | [Real-Time Object Detection Meets DINOv3，arXiv v5](https://arxiv.org/abs/2509.20787v5)，2026-10-27 修订 |
| 官方代码 | [Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) |
| 源码核对提交 | [f005f50](https://github.com/Intellindust-AI-Lab/DEIMv2/tree/f005f50ce565e63f6c298feccb51901a98c3d035)，2026-10-23 |
| 主要配置 | configs/deimv2/deimv2_dinov3_l_coco.yml |
| 基础配置 | configs/base/deimv2.yml |
| 模型权重 | [Intellindust 官方 Hugging Face 组织](https://huggingface.co/Intellindust) |
| DINOv3 | [DINOv3 论文](https://arxiv.org/abs/2508.10104) 与 [官方 GitHub](https://github.com/facebookresearch/dinov3) |

论文描述研究方法和实验，YAML 描述可运行配置，Hugging Face 配置描述实际发布的检测模型。三者有不一致时，本文会单独指出，不把不同版本拼成一个不存在的配置。

**为什么选 DEIMv2-X 追踪？**

X 是官方模型家族中的最大规格，使用 DINOv3 ViT-Small+，并采用 256 维特征和 6 层 Decoder，能够完整展示 DINOv3 + STA + 多尺度 Encoder + DETR Decoder 的主路线。L 使用 DINOv3 ViT-Small，M/S 使用从 DINOv3 蒸馏得到的 Tiny Backbone；Nano/Pico/Femto/Atto 则转向 HGNetv2 轻量 CNN 路线。后文会分别说明这些分支。

---

## 1. DEIMv2 想解决什么问题？

### 1.1 为什么要把 DINOv3 引入实时目标检测？

DINOv3 是一个自监督视觉预训练模型。通过大规模预训练，它能够学习比较通用的视觉特征，在不同图像和任务之间具有较强的迁移能力。

但一个预训练视觉 Backbone 并不等于一个完整的目标检测器。

目标检测除了需要判断图像中有什么，还必须回答：

- 目标具体在哪里？
- 一张图中有多少个目标？
- 多个目标如何分别定位？
- 大目标和小目标如何同时检测？
- 如何在精度和推理成本之间取得平衡？

DINOv3 的 ViT Backbone 原生主要产生步长为 16 的 Patch 特征，而检测器通常希望获得多个尺度的特征图。

因此，直接把 DINOv3 的最后一层特征接到一个分类头或普通检测头上，并不能自然解决多尺度目标检测问题。

DEIMv2 的核心研究问题是：

**如何把 DINOv3 的强语义特征适配到实时 DETR 检测框架中，同时保留多尺度定位能力和较低的推理成本？**

### 1.2 DEIMv2 的主要设计

DEIMv2 不是简单的 DINOv3 + Detection Head，而是由多个部分组成：

| 设计 | 解决的问题 |
|---|---|
| DINOv3 Backbone | 提供较强的通用语义特征 |
| Spatial Tuning Adapter（STA） | 将 ViT 的单尺度特征转换为检测所需的多尺度特征，并补充局部细节 |
| HybridEncoder / LiteEncoder | 在尺度内部进行特征交互，并完成跨尺度融合 |
| DEIM Transformer Decoder | 从候选位置中选择 Query，并逐层细化目标框 |
| Efficient Decoder | 使用 SwiGLU、RMSNorm 和 Gateway，并将由初始参考框生成的 Query Position Embedding 在各 Decoder 层间复用 |
| Dense O2O | 通过数据增强增加训练图片中的目标数量，增强一对一监督 |
| Copy-Blend | 在对象级别增加训练目标，而不是只在整张图像级别做增强 |
| MAL、FGL、DDF | 改进匹配质量、分类监督和边界框定位监督 |

可以先用一句话概括：

**DEIMv2 = DINOv3 + STA（或轻量 HGNetv2）+ 多尺度 Encoder + 实时 DETR Decoder + DEIM 训练策略 + D-FINE 风格的定位细化。**

这里的加号表示技术组合，并不意味着这些模块全部由 DEIMv2 首次提出。

### 1.3 它和原始 DETR 有什么根本区别？

原始 DETR 的标准检测流程是：

1. Backbone 提取单尺度特征。
2. Transformer Encoder 对所有图像 Token 进行全局交互。
3. 使用固定数量的可学习 Object Queries。
4. Decoder 通过 Cross-Attention 从图像 Memory 中读取特征。
5. Hungarian Matching 建立 Query 与 GT 的一对一关系。

DEIMv2 沿用端到端集合预测的思路，但 Query 的来源、特征处理和 Decoder 都发生了变化：

| 对比项 | 原始 DETR | DEIMv2 |
|---|---|---|
| Backbone | ResNet-50 等 CNN | DINOv3 ViT 或 HGNetv2 |
| 特征尺度 | 标准检测版主要使用单尺度 | 多尺度特征 |
| Query 来源 | 可学习的 Query Embedding | Encoder 输出中 Top-K 选择的候选特征 |
| Query 初始化 | Query Content 初始为零 | 默认从 Top-K Encoder Memory 中取特征 |
| 参考位置 | 原始 DETR 没有这种 Anchor Top-K 初始化 | 根据特征网格生成参考框，再预测修正量 |
| Decoder Cross-Attention | 全局 Cross-Attention | Multi-Scale Deformable Cross-Attention |
| 训练匹配 | Hungarian Matching | Hungarian Matching，并在训练后期切换匹配代价 |
| 训练辅助机制 | Auxiliary Loss | Denoising Query、Encoder Auxiliary、Decoder Auxiliary、Dense O2O |
| 边界框回归 | 直接回归归一化坐标 | Fine-Grained Distribution Refinement |
| 推理后处理 | 无传统 NMS | Top-K 后处理，无传统 NMS |

所以，DEIMv2 不是把原始 DETR 的 Query 数量简单增加，也不是只换了一个更强的 Backbone，而是对检测特征、Query 初始化、Decoder 和训练监督都做了调整。

### 1.4 DEIM、D-FINE、RT-DETR 和 DINOv3 分别贡献了什么？

| 方法 | 主要贡献 | 在 DEIMv2 中的关系 |
|---|---|---|
| RT-DETR / RT-DETRv2 | Backbone、Hybrid Encoder、Decoder 的实时 DETR 组织方式 | DEIMv2 的整体架构沿用相近思路 |
| DEIM | Dense O2O、Matchability-Aware Loss（MAL） | DEIMv2 继承并扩展其训练策略 |
| D-FINE | Fine-Grained Distribution Refinement、FGL、DDF 等定位设计 | DEIMv2 的边界框分布细化和 Local Loss 使用相关设计 |
| DINOv3 | 自监督视觉预训练 | 为 S/M/L/X 提供 ViT Backbone |
| HGNetv2 | 高效 CNN Backbone | 为 Nano/Pico/Femto/Atto 提供轻量 Backbone |

需要注意：论文中引用一个方法，不代表整个方法都被原样搬过来。具体实现以 DEIMv2 自己的配置和源码为准。

---

## 2. DEIMv2 整体架构

### 2.1 整体数据流

![DEIMv2 整体网络结构](./assets/deimv2-overview.svg)

DEIMv2 的主干检测流程可以分为五个部分：

1. **Backbone**：从输入图片提取视觉特征。
2. **Feature Adapter / Encoder**：构建和融合多尺度特征。
3. **Encoder Output + Query Selection**：为每个空间位置生成分类和框预测，从中选择 Top-K Query。
4. **Transformer Decoder**：通过 Self-Attention 和 Multi-Scale Deformable Cross-Attention 逐层更新 Query。
5. **Prediction + PostProcessor**：输出类别分数和 Bounding Box，再通过 Top-K 得到最终检测结果。

其中，训练阶段还会额外加入 Denoising Query，并计算 Hungarian Matching、MAL、BBox Loss、FGL、DDF 等损失。

### 2.2 八种官方模型规格

DEIMv2 并不是只有一个 DINOv3-L 模型，而是一个包含八种规格的模型家族。

| 规格 | Backbone | Encoder | 输出尺度 | Decoder 层数 | Query 数 | 输入尺寸 |
|---|---|---|---|---:|---:|---:|
| X | DINOv3 ViT-Small+ | HybridEncoder | 1/8、1/16、1/32 | 6 | 300 | 640 |
| L | DINOv3 ViT-Small | HybridEncoder | 1/8、1/16、1/32 | 4 | 300 | 640 |
| M | ViT-Tiny+ | HybridEncoder | 1/8、1/16、1/32 | 4 | 300 | 640 |
| S | ViT-Tiny | HybridEncoder | 1/8、1/16、1/32 | 4 | 300 | 640 |
| Nano | HGNetv2-B0 | HybridEncoder | 1/16、1/32 | 3 | 300 | 640 |
| Pico | HGNetv2-Pico | LiteEncoder | 1/16、1/32 | 3 | 200 | 640 |
| Femto | HGNetv2-Femto | LiteEncoder | 1/16、1/32 | 3 | 150 | 416 |
| Atto | HGNetv2-Atto | LiteEncoder | 1/16、1/32 | 3 | 100 | 320 |

可以看到，DEIMv2 有两条 Backbone 路线：

- S/M/L/X：使用 DINOv3 或由 DINOv3 蒸馏得到的 ViT。
- Nano/Pico/Femto/Atto：使用不同规模的 HGNetv2。

这两条路线并不是同一网络简单地缩小宽度和深度，而是采用了不同的特征适配模块。

### 2.3 先明确一个容易误解的名称：DEIMv2-L 并不是 DINOv3 ViT-L

DEIMv2 的 L/X 是检测器的规格名称，不是 DINOv3 Backbone 的型号名称。

具体来说：

- DEIMv2-L 使用 DINOv3 ViT-Small/16。
- DEIMv2-X 使用 DINOv3 ViT-Small+/16。
- DEIMv2-M 使用 ViT-Tiny+。
- DEIMv2-S 使用 ViT-Tiny。

DINOv3 ViT-Small 和 ViT-Small+ 都是 12 层、384 维的 Backbone。

因此，不能把 DEIMv2-L 理解为使用 DINOv3 ViT-L。模型规格 L 和 Backbone 规格 ViT-L 是两个不同概念。

---

## 3. 输入图片与预处理

### 3.1 主线输入尺寸

官方 DEIMv2-X COCO 配置使用：

$$
H=W=640
$$

输入图片转换为 PyTorch 的 NCHW 格式：

$$
X\in\mathbb{R}^{B\times3\times640\times640}
$$

单张图片时：

$$
X\in\mathbb{R}^{1\times3\times640\times640}
$$

这里的 3 表示 RGB 三个颜色通道。

官方 X 配置中的主要预处理包括：

1. Mosaic、RandomPhotometricDistort、RandomZoomOut、RandomIoUCrop 等训练增强。
2. SanitizeBoundingBoxes，清理裁剪或增强后无效的框。
3. RandomHorizontalFlip。
4. Resize 到 $640\times640$。
5. ConvertPILImage，将图像转换为 Float Tensor，并缩放到 $[0,1]$。
6. Normalize，使用 ImageNet 均值和标准差。
7. ConvertBoxes，将 Bounding Box 转换为归一化的 $cxcywh$ 格式。

验证阶段不执行 Mosaic、MixUp、Copy-Blend 等随机增强，主要执行 Resize、图像转换和 Normalize。

### 3.2 图像归一化

DEIMv2-X 使用的均值和标准差为：

$$
\mu=[0.485,0.456,0.406]
$$

$$
\sigma=[0.229,0.224,0.225]
$$

对每个通道执行：

$$
X'=\frac{X-\mu}{\sigma}
$$

### 3.3 Bounding Box 的表示

DEIMv2 的训练标签使用归一化的中心点格式：

$$
b=(c_x,c_y,w,h)
$$

其中：

- $c_x$：框中心点的归一化横坐标。
- $c_y$：框中心点的归一化纵坐标。
- $w$：框宽度除以图片宽度。
- $h$：框高度除以图片高度。

所以标签框的四个值通常位于 $[0,1]$ 范围内。

这与后续 Decoder 输出的 Bounding Box 格式一致，方便计算 L1、GIoU 和分布式回归损失。

---

## 4. Backbone：DINOv3 ViT-Small+ 如何提取图像特征？

### 4.1 ViT-Small 的基本配置

DEIMv2-X 使用：

- 模型：DINOv3 ViT-Small+。
- Patch Size：16。
- Transformer Blocks：12。
- Hidden Dimension：384。
- Attention Heads：6。
- 每个 Head 的维度：64。

输入图片：

$$
X:[B,3,640,640]
$$

经过 Patch Embedding，使用卷积核大小为 $16\times16$、Stride=16 的卷积，将图片切分为 Patch：

$$
H_p=\frac{640}{16}=40
$$

$$
W_p=\frac{640}{16}=40
$$

Patch 数量：

$$
N=40\times40=1600
$$

每个 Patch 映射为 384 维向量：

$$
X_{patch}:[B,1600,384]
$$

DINOv3 还包含 Class Token 和 Storage Tokens。官方实现提取中间层特征时会将这些特殊 Token 与 Patch Token 区分，送入 STA 的是空间 Patch 特征，而不是把 Class Token 当作一个空间位置。

因此，后续的空间特征图尺寸为：

$$
[B,384,40,40]
$$

### 4.2 为什么不只取最后一层特征？

ViT 的不同深度包含不同层次的信息。

可以粗略理解为：

- 较浅层：保留更多局部纹理、边缘和结构。
- 中间层：局部结构与语义逐渐结合。
- 深层：具有更强的语义表达和全局上下文。

如果只取最后一层，虽然语义信息较强，但会损失一部分中间层特征中有价值的空间信息。

DEIMv2 的配置会从多个 Transformer Block 中提取特征。

以 X 配置为例：

~~~yaml
name: dinov3_vits16plus
interaction_indexes: [5, 8, 11]
finetune: True
conv_inplane: 64
hidden_dim: 256
~~~

这里的 interaction_indexes 是源码中的 Python Block 索引。源码按从 0 开始的索引访问 Block，因此 [5,8,11] 对应第 6、9、12 个 Block。

论文正文使用“第 5、8、11 层”的自然语言表述。论文层号和 Python 配置索引的口径需要区分，不能直接把配置数字当作从 1 开始的层号。

### 4.3 DINOv3 的中间层输出 Shape

每个选中的 Block 都输出：

$$
[B,1600,384]
$$

其中：

- B：Batch Size。
- 1600：$40\times40$ 个 Patch。
- 384：每个 Patch 的特征维度。

接下来需要将序列重新恢复成二维特征图：

$$
[B,1600,384]
\rightarrow
[B,384,1600]
$$

再 reshape：

$$
[B,384,40,40]
$$

所以三个中间层最初的空间特征尺寸都相同：

| Block | Token Shape | 还原后的 Feature Map |
|---|---|---|
| Block 6 | $[B,1600,384]$ | $[B,384,40,40]$ |
| Block 9 | $[B,1600,384]$ | $[B,384,40,40]$ |
| Block 12 | $[B,1600,384]$ | $[B,384,40,40]$ |

注意：它们的空间尺寸相同，但特征语义来自不同深度的 Transformer Block。

### 4.4 DINOv3 Backbone 是否冻结？

DEIMv2-X 配置明确写了：

~~~yaml
finetune: True
~~~

源码只有在 finetune=False 时才会执行：

~~~python
self.dinov3.eval()
self.dinov3.requires_grad_(False)
~~~

因此，L/X 的 DINOv3 Backbone 默认参与微调，不是固定不动的特征提取器。

S/M 配置没有显式写 finetune，使用 DINOv3STAs 的默认值 True，同样会参与训练。

这意味着训练时，梯度不仅更新 STA、Encoder 和 Decoder，也会更新 DINOv3 Backbone 的可训练参数。

---

## 5. Spatial Tuning Adapter（STA）：如何把 ViT 单尺度特征变成多尺度特征？

### 5.1 为什么需要 STA？

DINOv3 ViT-Small+ 的 Patch Size 为 16，因此原生空间特征为：

$$
[B,384,40,40]
$$

相对于 $640\times640$ 的输入，它的输出步长为 16。

但目标检测器通常需要不同分辨率的特征：

- P3/8：更高分辨率，适合小目标。
- P4/16：中等分辨率。
- P5/32：较低分辨率，适合较大目标。

如果只把 ViT 最后一层特征送给检测头，就缺少不同层级的空间表示。

STA 的设计是：

1. 从 DINOv3 的多个 Block 提取语义特征。
2. 通过双线性插值，将这些特征调整到不同空间尺度。
3. 同时使用一个轻量 CNN 分支，从原始图片提取局部空间细节。
4. 将语义特征与局部细节特征融合。
5. 通过 $1\times1$ 卷积统一通道数。

整体结构：

![DINOv3 与 STA 的双路径特征融合](./assets/deimv2-sta.svg)

### 5.2 语义路径：从三个 Block 构造三个尺度

三个 Block 的原始输出均为：

$$
[B,384,40,40]
$$

STA 根据特征层级进行双线性插值。

第一路：

$$
[B,384,40,40]
\rightarrow
[B,384,80,80]
$$

第二路：

$$
[B,384,40,40]
\rightarrow
[B,384,40,40]
$$

第三路：

$$
[B,384,40,40]
\rightarrow
[B,384,20,20]
$$

最终得到：

| 语义特征 | Shape | Stride |
|---|---|---:|
| Semantic P3 | $[B,384,80,80]$ | 8 |
| Semantic P4 | $[B,384,40,40]$ | 16 |
| Semantic P5 | $[B,384,20,20]$ | 32 |

这里的双线性插值本身没有可学习参数。

但要注意：**无参数的是 Resize 操作，不是整个 STA。** STA 中的 CNN、通道投影卷积和归一化层都是可学习模块。

### 5.3 空间细节路径：Spatial Prior Module

只对 ViT 特征进行插值，并不能凭空恢复已经丢失的局部细节。

因此，STA 还设计了一条从原始 RGB 图片出发的轻量 CNN 分支。

输入：

$$
X:[B,3,640,640]
$$

X 配置：

$$
conv\_inplane=64
$$

#### 第一步：Stem

先经过一个 $3\times3$、Stride=2 的卷积：

$$
[B,3,640,640]
\rightarrow
[B,64,320,320]
$$

然后经过 SyncBatchNorm、GELU 和 $3\times3$、Stride=2 的 MaxPool：

$$
[B,64,320,320]
\rightarrow
[B,64,160,160]
$$

这一步得到 1/4 尺度的中间特征，但它不会直接作为最终输出。

#### 第二步：Conv2，生成 1/8 特征

Conv2 使用 $3\times3$、Stride=2：

$$
[B,64,160,160]
\rightarrow
[B,128,80,80]
$$

这里通道数从 32 变为：

$$
2\times64=128
$$

#### 第三步：Conv3，生成 1/16 特征

Conv3 再次下采样：

$$
[B,128,80,80]
\rightarrow
[B,256,40,40]
$$

通道数为：

$$
4\times64=256
$$

#### 第四步：Conv4，生成 1/32 特征

Conv4：

$$
[B,256,40,40]
\rightarrow
[B,256,20,20]
$$

因此，Spatial Prior Module 最终返回：

| 输出 | Shape | Stride |
|---|---|---:|
| Detail P3 | $[B,128,80,80]$ | 8 |
| Detail P4 | $[B,256,40,40]$ | 16 |
| Detail P5 | $[B,256,20,20]$ | 32 |

可以看到，这条 CNN 路径不负责提供最强的全局语义，而是补充高分辨率的边缘、纹理和局部空间结构。

### 5.4 Bi-Fusion：语义特征与细节特征如何融合？

现在有两组特征：

**DINOv3 语义特征：**

- $[B,384,80,80]$
- $[B,384,40,40]$
- $[B,384,20,20]$

**CNN 细节特征：**

- $[B,128,80,80]$
- $[B,256,40,40]$
- $[B,256,20,20]$

同尺度特征先沿 Channel 维度拼接。

P3：

$$
Concat:
[B,384+128,80,80]
$$

$$
[B,512,80,80]
$$

P4：

$$
[B,384+256,40,40]
=
[B,640,40,40]
$$

P5：

$$
[B,384+256,20,20]
=
[B,640,20,20]
$$

随后分别使用 $1\times1$ 卷积，将通道数投影到 256，并经过 SyncBatchNorm：

$$
P_3:[B,256,80,80]
$$

$$
P_4:[B,256,40,40]
$$

$$
P_5:[B,256,20,20]
$$

源码中这一过程对应：

~~~python
fused_feats.append(
    torch.cat([sem_feat, detail_feat], dim=1)
)

c2 = self.norms[0](self.convs[0](fused_feats[0]))
c3 = self.norms[1](self.convs[1](fused_feats[1]))
c4 = self.norms[2](self.convs[2](fused_feats[2]))
~~~

论文把语义和局部细节的融合概括为 Bi-Fusion。实际源码中的关键操作是同尺度 Concat，再使用 $1\times1$ Conv + SyncBatchNorm 进行通道融合。

### 5.5 STA 到底解决了什么问题？

STA 的两条路径各自提供不同信息：

| 路径 | 输入 | 主要作用 |
|---|---|---|
| DINOv3 | 多个 ViT Block 的 Patch 特征 | 提供较强的语义表达 |
| Spatial Prior | 原始 RGB 图片 | 提取局部结构和细节 |
| Bi-Fusion | 两路同尺度特征 | 将语义与空间细节映射到统一特征空间 |

它不是简单地把一张 $40\times40$ 的特征图放大成 $80\times80$，而是同时引入了真正从原图提取的高分辨率局部特征。

但 STA 仍然不能保证恢复所有小目标信息。原始 ViT Patch 已经将 $16\times16$ 的图像区域映射为一个 Token，插值不会创造新的原始像素信息。CNN 细节路径可以补充信息，但是否足够仍然取决于目标尺寸、输入分辨率和训练数据。

---

## 6. HGNetv2：Nano、Pico、Femto、Atto 的轻量 Backbone 路线

### 6.1 为什么 DEIMv2 需要第二条 Backbone 路线？

DINOv3 适合追求更强语义表达的模型，但并不是所有部署场景都能承受 ViT 的计算和显存开销。

例如：

- 手机端。
- 低功耗嵌入式设备。
- 资源受限的边缘设备。
- 对模型体积和延迟要求特别严格的系统。

因此，DEIMv2 还提供了 Nano、Pico、Femto、Atto 四种轻量级模型。

这些模型使用 HGNetv2 系列，而不是 DINOv3。

### 6.2 Nano：HGNetv2-B0 + HybridEncoder

Nano 使用 HGNetv2-B0，并从 Backbone 中取两个输出：

| 输出 | Backbone 通道 | Stride |
|---|---:|---:|
| Feature 1 | 512 | 16 |
| Feature 2 | 1024 | 32 |

以 $640\times640$ 输入为例：

$$
F_{16}:[B,512,40,40]
$$

$$
F_{32}:[B,1024,20,20]
$$

然后通过 HybridEncoder 将两个尺度的特征投影到 128 维：

$$
[B,128,40,40]
$$

$$
[B,128,20,20]
$$

Nano 仍然使用 HybridEncoder，只是它的输入尺度数量从三个变为两个。

### 6.3 Pico、Femto、Atto：裁剪 HGNetv2 + LiteEncoder

这三个模型进一步缩小 Backbone：

- Pico：保留 HGNetv2-Pico 的主要阶段，输出到 1/16。
- Femto：进一步减少 Pico 最后阶段的 Block 数量。
- Atto：进一步缩小最后阶段的通道数。

它们只提供一个主要的 1/16 特征，然后由 LiteEncoder 生成 1/32 特征。

以 Pico 为例，输入 $640\times640$：

$$
F_{16}:[B,512,40,40]
$$

LiteEncoder 先投影到 112 通道：

$$
[B,112,40,40]
$$

再通过 AvgPool + Conv 生成 1/32 特征：

$$
[B,112,20,20]
$$

因此，LiteEncoder 最终输出两个尺度：

- 1/16：$[B,112,40,40]$
- 1/32：$[B,112,20,20]$

Femto 使用 96 通道、输入 416；Atto 使用 64 通道、输入 320。

### 6.4 LiteEncoder 中的 GAP Fusion

LiteEncoder 中有一个 GAP_Fusion 模块。

它首先执行 Global Average Pooling：

$$
GAP(X)\in\mathbb{R}^{B\times C\times1\times1}
$$

然后与原特征相加：

$$
X'=X+GAP(X)
$$

最后使用 $1\times1$ Conv + Norm 处理。

这里的全局平均池化结果会广播到每个空间位置，使特征能够获得全局上下文信息。

需要特别区分：

- STA 的 Bi-Fusion：融合 DINOv3 语义特征与 CNN 局部细节特征。
- LiteEncoder 的 GAP_Fusion：对下采样后的特征加入全局平均池化信息。

两者不是同一个模块，也不是同一种融合操作。

---

## 7. Encoder：HybridEncoder 如何进行多尺度特征融合？

### 7.1 为什么需要 HybridEncoder？

经过 Backbone 和 STA 后，模型已经有多个尺度的特征。

但这些特征仍然需要进一步处理：

- 同一尺度内部的空间位置需要交互。
- 不同尺度之间需要交换语义和定位信息。
- 最终输出需要适合 Decoder 使用的统一通道维度。

DEIMv2 的主力 DINOv3 路线和 Nano 使用 HybridEncoder。

它可以分为两部分：

1. Intra-scale Feature Interaction：同一尺度内部的特征交互。
2. Cross-scale Feature Fusion：不同尺度之间的特征融合。

### 7.2 先看 X 模型的输入

STA 输出：

$$
P_3:[B,256,80,80]
$$

$$
P_4:[B,256,40,40]
$$

$$
P_5:[B,256,20,20]
$$

HybridEncoder 的配置：

~~~yaml
HybridEncoder:
  in_channels: [256, 256, 256]
  hidden_dim: 256
  dim_feedforward: 1024
  use_encoder_idx: [2]
  num_encoder_layers: 1
  nhead: 8
  version: deim
  csp_type: csp2
  expansion: 1.25
  depth_mult: 1.37
  fuse_op: sum
~~~

由于输入和隐藏维度都是 256，所以 Input Projection 对这三个特征使用 Identity，不需要额外改变通道数。

### 7.3 为什么只对 P5 使用 Transformer Encoder？

配置：

~~~yaml
use_encoder_idx: [2]
num_encoder_layers: 1
~~~

索引 2 对应第三个特征，也就是 P5/32。

P5 的 Shape：

$$
[B,256,20,20]
$$

Flatten 后：

$$
[B,400,256]
$$

再加入二维 Sine-Cosine Position Embedding，送入一个 Transformer Encoder Layer。

配置中：

- Attention Heads：8。
- Head Dimension：$256/8=32$。
- FFN Dimension：1024。
- Activation：GELU。
- Encoder Layers：1。

这里的 Transformer Encoder 只对 400 个 Token 做全局交互，而不是对 P3 的 6400 个 Token 做全局 Attention。

这样可以在获得高层全局语义交互的同时，控制计算成本。

### 7.4 FPN：自顶向下融合

完成 P5 的尺度内交互后，开始跨尺度融合。

首先将 P5 经过 Lateral Conv，再上采样 2 倍：

$$
[B,256,20,20]
\rightarrow
[B,256,40,40]
$$

与 P4 逐元素相加：

$$
F_4=Up(P_5)+P_4
$$

得到：

$$
[B,256,40,40]
$$

然后经过 RepNCSPELAN5 进行特征处理。

接着继续上采样：

$$
[B,256,40,40]
\rightarrow
[B,256,80,80]
$$

与 P3 相加：

$$
F_3=Up(F_4)+P_3
$$

再经过 RepNCSPELAN5。

这就是 FPN 的自顶向下路径：将深层语义信息传递给高分辨率特征。

### 7.5 PAN：自底向上融合

FPN 得到高分辨率特征后，HybridEncoder 再增加自底向上的路径。

先对 FPN 输出的 P3 特征进行下采样：

$$
[B,256,80,80]
\rightarrow
[B,256,40,40]
$$

与 FPN 中的 P4 特征相加，再经过 RepNCSPELAN5。

然后继续下采样：

$$
[B,256,40,40]
\rightarrow
[B,256,20,20]
$$

与原有 P5 特征相加，再经过 RepNCSPELAN5。

整体结构：

![HybridEncoder 中的 FPN 与 PAN 特征融合](./assets/deimv2-encoder.svg)

### 7.6 这里的 FPN + PAN 为什么使用 Add，而不是 Concat？

HybridEncoder 的配置中：

~~~yaml
fuse_op: sum
~~~

因此两路特征使用逐元素相加：

$$
F=A+B
$$

这要求两路特征的 Batch、Channel、Height、Width 全部相同。

例如：

$$
A:[B,256,40,40]
$$

$$
B:[B,256,40,40]
$$

相加后仍然是：

$$
F:[B,256,40,40]
$$

这与很多 YOLO Neck 中常见的 Concat 不同。

Concat 会让通道数增加，而 Add 不会增加通道数。

所以不能只看到 FPN + PAN 就认为它一定使用 Concat。实际融合方式要以对应模型的源码和配置为准。

### 7.7 RepNCSPELAN5 在这里做什么？

HybridEncoder 的 DEIM 版本使用 RepNCSPELAN5。

可以把它理解为一个 CSP + ELAN 风格的特征处理模块：

1. 使用 $1\times1$ Conv 调整输入通道。
2. 将特征沿 Channel 维度拆分成两个分支。
3. 一个分支保留较直接的信息路径。
4. 另一个分支经过多个 CSPLayer2 / VGGBlock 进行特征提取。
5. 将不同阶段的特征 Concat。
6. 再使用 $1\times1$ Conv 融合为目标通道数。

它的作用不是改变特征图的空间分辨率，而是在已经融合的特征上进行进一步的特征提取。

对于 X 模型，最终仍然得到：

| 输出 | Shape | Stride |
|---|---|---:|
| P3 | $[B,256,80,80]$ | 8 |
| P4 | $[B,256,40,40]$ | 16 |
| P5 | $[B,256,20,20]$ | 32 |

### 7.8 LiteEncoder 与 HybridEncoder 的区别

| 对比项 | HybridEncoder | LiteEncoder |
|---|---|---|
| 主要用途 | DINOv3 S/M/L/X、HGNetv2 Nano | Pico、Femto、Atto |
| 输入尺度 | 2 或 3 个尺度 | 1 个尺度 |
| Transformer Encoder | 有，按配置选择尺度 | 没有 |
| 多尺度生成 | Backbone/STA 已提供多尺度 | 从单尺度下采样生成第二尺度 |
| 跨尺度融合 | FPN + PAN | 简化的 FPN + PAN |
| 主要融合 | Sum 或配置指定方式 | Sum |
| 复杂度 | 相对更高 | 更轻量 |

---

## 8. Multi-scale Features：多尺度特征如何展平成 Memory？

### 8.1 为什么要 Flatten？

HybridEncoder 输出的是二维特征图：

$$
P_3:[B,256,80,80]
$$

$$
P_4:[B,256,40,40]
$$

$$
P_5:[B,256,20,20]
$$

Transformer Decoder 的 Cross-Attention 需要读取一组特征序列，因此要先把每个尺度的二维空间展平。

P3：

$$
[B,256,80,80]
\rightarrow
[B,6400,256]
$$

P4：

$$
[B,256,40,40]
\rightarrow
[B,1600,256]
$$

P5：

$$
[B,256,20,20]
\rightarrow
[B,400,256]
$$

### 8.2 三个尺度拼接

沿 Token 维度拼接：

$$
N=6400+1600+400=8400
$$

最终：

$$
Memory\in\mathbb{R}^{B\times8400\times256}
$$

单张图片：

$$
Memory:[1,8400,256]
$$

同时保存每个尺度的空间尺寸：

$$
spatial\_shapes=
[(80,80),(40,40),(20,20)]
$$

这些信息后续会用于 Multi-Scale Deformable Attention，将展平后的 Token 重新映射回对应的二维特征图。

### 8.3 8400 个 Token 分别代表什么？

| 来源 | 空间位置数量 | 每个 Token 的维度 |
|---|---:|---:|
| P3/8 | 6400 | 256 |
| P4/16 | 1600 | 256 |
| P5/32 | 400 | 256 |
| 合计 | 8400 | 256 |

所以：

$$
Memory:[B,8400,256]
$$

这里的 8400 不是 Query 数量，而是 Encoder 输出的多尺度空间 Token 总数。

后面会从这 8400 个位置中选出 300 个 Query。

---

## 9. Anchor Generation 与 Query Selection：300 个 Query 从哪里来？

### 9.1 原始 DETR 的 Query 与 DEIMv2 有什么不同？

原始 DETR 使用固定数量的可学习 Query Embedding。

DEIMv2 默认：

~~~yaml
learn_query_content: False
query_select_method: default
num_queries: 300
~~~

它不是直接从一个可学习 Embedding 表中取 300 个 Query Content，而是：

1. 为多尺度特征图上的每个位置生成一个初始参考框。
2. 让 Encoder 为所有位置预测类别分数和框修正量。
3. 按分类分数选出 Top-K 位置。
4. 将对应的 Encoder Memory 特征作为 Decoder Query Content。
5. 将对应的预测框作为 Decoder 的初始参考位置。

因此，DEIMv2 的 Query 来自 Encoder 的候选预测，而不是随机初始化的 300 个可学习 Query Content。

### 9.2 Anchor Generation：为每个特征位置生成参考框

对于每个特征层，首先生成归一化网格中心点。

对于特征图中的位置 $(i,j)$：

$$
c_x=\frac{j+0.5}{W}
$$

$$
c_y=\frac{i+0.5}{H}
$$

再为不同尺度设置不同的初始宽高：

$$
w=h=0.05\times2^l
$$

其中 $l$ 是特征层级：

| 层级 | Feature | 初始宽高 |
|---|---|---:|
| 0 | P3/8 | 0.05 |
| 1 | P4/16 | 0.10 |
| 2 | P5/32 | 0.20 |

所以每个空间位置对应一个四维参考框：

$$
a_{ij}=(c_x,c_y,w,h)
$$

对于 X 模型，三个尺度总共有 8400 个参考框：

$$
A:[B,8400,4]
$$

接下来使用 inverse sigmoid 将参考框转换为未激活空间：

$$
A_{unact}=\log\frac{A}{1-A}
$$

这样可以方便后续通过加法预测框修正量。

注意：这里的 Anchor 是每个特征网格位置对应的参考框，不是 YOLO 中每个位置预设多种宽高比的 Anchor Templates。

### 9.3 Encoder 分类预测、Top-K 与框预测的真实顺序

这里需要特别区分 **分类头、Top-K 和 Encoder Box Head**。它们不是同时对 8400 个位置都输出完整预测。

首先，Encoder Memory：

$$
Memory:[B,8400,256]
$$

**第一步：对全部 8400 个位置做分类。**

源码先执行：

~~~python
enc_outputs_logits = self.enc_score_head(memory)
~~~

因此：

$$
[B,8400,256]
\xrightarrow{Classification\ Head}
[B,8400,80]
$$

这里的 80 是 COCO 类别数量。每个空间位置都有 80 个类别 Logits。

**第二步：根据分类分数选择 Top-300。**

默认的 Query Selection 先对每个位置的 80 个类别分数取最大值：

$$
s_i=\max_{c\in\{0,\ldots,79\}}z_{i,c}
$$

再从 8400 个位置中选出分数最高的 300 个位置：

$$
Indices_{topk}:[B,300]
$$

根据同一组索引，同时从 Memory、分类分数和 Anchor 中 Gather：

| Gather 内容 | Shape |
|---|---|
| Top-K Memory | $[B,300,256]$ |
| Top-K 分类 Logits | $[B,300,80]$（训练时保存） |
| Top-K Anchors | $[B,300,4]$ |

**第三步：只对选中的 300 个 Memory 执行 Encoder Box Head。**

源码实际顺序：

~~~python
enc_topk_bbox_unact = (
    self.enc_bbox_head(enc_topk_memory)
    + enc_topk_anchors
)
~~~

因此：

$$
[B,300,256]
\xrightarrow{Encoder\ Box\ Head}
[B,300,4]
$$

再与选中的 Anchor（未激活空间）相加：

$$
B_{enc}^{unact}
=
Head_{box}(Memory_{topk})+A_{topk}^{unact}
$$

经过 Sigmoid 后得到 300 个初始框：

$$
B_{enc}:[B,300,4]
$$

**重要纠正：官方这条执行路径并没有先为 8400 个位置全部运行 Encoder Box Head。** 8400 个位置都有 Anchor 和分类分数，但 Box Head 只处理 Top-K 选出的 300 个 Memory。因此，不能把 Encoder Box Head 的输出写成 $[B,8400,4]$。

### 9.4 Query Selection：300 个正常 Query 如何形成？

经过上面的过程，已经得到：

- $Memory_{topk}:[B,300,256]$
- $B_{enc}^{unact}:[B,300,4]$
- $Logits_{topk}:[B,300,80]$（训练时用于 Encoder 辅助监督）

DEIMv2-X 的默认配置：

~~~yaml
num_queries: 300
learn_query_content: False
query_select_method: default
~~~

**Normal Query Content** 默认直接取 Top-K Memory：

$$
Q_{normal}=Memory_{topk}.detach()
$$

所以：

$$
Q_{normal}:[B,300,256]
$$

这里的 detach 表示这条 Query Content 路径不把梯度传回被 Gather 的 Memory；但 Decoder 的 Cross-Attention 仍会读取原始 Memory，因此 Backbone 和 Encoder 仍能通过 Cross-Attention 等其他路径获得梯度。

**Normal Reference Boxes** 则来自 Top-K Anchor 与 Encoder Box Head 的修正：

$$
R_{normal}=B_{enc}^{unact}.detach()
$$

其 Shape：

$$
R_{normal}:[B,300,4]
$$

这里的 4 是参考框的 $(c_x,c_y,w,h)$，处于 inverse-sigmoid 未激活空间。

所以正常 Query 不是一个孤立的 256 维向量，而是由两部分共同描述：

| 输入 | Shape | 来源 |
|---|---|---|
| Query Content | $[B,300,256]$ | Top-K Encoder Memory |
| Reference Boxes | $[B,300,4]$ | Top-K Anchor + Encoder Box Head |

训练时，后面还会把 DN Query 拼接在这 300 个正常 Query 前面；推理时则只使用这 300 个正常 Query。

![Anchor Generation 与 Top-K Query Selection](./assets/deimv2-query-selection.svg)


---

## 10. Denoising Query：训练时为什么要额外加入带噪声的 GT？

### 10.1 Denoising Query 的目的

DEIMv2 的 Denoising Query（DN Query）是一种**只在训练阶段使用的辅助 Query**。

它不是 Copy-Blend，也不是把植物像素复制到图片里：

- Mosaic、MixUp、Copy-Blend 会改变训练图片及其标注。
- Denoising 不修改图片，而是直接使用标注中的 GT 类别和框，复制多组后加入人工噪声。
- Decoder 的任务是从带噪声的类别提示和参考框中恢复正确的类别与位置。

它的核心目的，是给 Decoder 提供一批已知监督对应关系的训练样本，降低训练初期 Query 与 GT 建立对应关系的难度。

### 10.2 DN Query 的数量为什么不是固定的 100？

基础配置：

~~~yaml
num_queries: 300
num_denoising: 100
label_noise_ratio: 0.5
box_noise_scale: 1.0
~~~

num_queries=300 是正常 Query 数量；num_denoising=100 是计算 DN 分组数量的基准参数，并不是最终 DN Query 的固定数量。

源码先统计当前 Batch 中每张图片的 GT 数量，并取最大值：

$$
N_{max}=\max_{b\in Batch}N_{GT}^{(b)}
$$

分组数：

$$
G=\max\left(1,\left\lfloor\frac{num\_denoising}{N_{max}}\right\rfloor\right)
$$

每个 Group 包含两份 GT 序列：

- Positive DN：正样本组。
- Negative DN：负样本组。

所以 DN 序列长度为：

$$
N_{DN}=2N_{max}G
$$

例如，假设 Batch Size 为 1，图片中有 6 个 GT：

$$
N_{max}=6,\qquad
G=\left\lfloor\frac{100}{6}\right\rfloor=16
$$

$$
N_{DN}=2\times6\times16=192
$$

其中：

- Positive DN：$6\times16=96$ 个。
- Negative DN：$6\times16=96$ 个。

因此，训练时正常 Query 与 DN Query 拼接后的总数为：

$$
N_{total}=300+192=492
$$

注意：如果 Batch 中不同图片的 GT 数量不同，代码会把每张图片的 GT 序列填充到当前 Batch 的 $N_{max}$，使 Batch 内 DN Query 的张量长度一致；填充位置使用专门的 Padding 类别 ID 和 Padding Mask。若整个 Batch 没有 GT，源码会直接跳过 DN Query 构造。

### 10.3 DN Query 的 256 维从哪里来？——可学习的类别 Embedding 表

这是理解 DN Query 最关键的地方。

Normal Query 的 256 维来自 Encoder 的图像特征：

$$
Q_{normal}:[B,300,256]
$$

DN Query 的 256 维则**不是来自 Encoder，也不是从 GT 框坐标直接变换而来**，而是来自 DEIMv2 在 Decoder 中单独定义的一张可学习类别 Embedding 表。

官方源码在 DEIMTransformer 初始化时定义；只有配置 num_denoising 大于 0 时才创建这张表：

~~~python
self.denoising_class_embed = nn.Embedding(
    num_classes + 1,
    hidden_dim,
    padding_idx=num_classes
)
init.normal_(self.denoising_class_embed.weight[:-1])
~~~

以 COCO 80 类、hidden_dim=256 为例：

$$
E\in\mathbb{R}^{(80+1)\times256}
$$

也就是一张 $81\times256$ 的参数表：

| 行索引 | 含义 | 是否为真实类别 |
|---:|---|---|
| 0 | 类别 ID 0 的 Embedding | 是 |
| 1 | 类别 ID 1 的 Embedding | 是 |
| $\vdots$ | $\vdots$ | $\vdots$ |
| 79 | 类别 ID 79 的 Embedding | 是 |
| 80 | Padding 专用 Embedding | 否 |

**这张表的来源、初始化和可学习性分别是什么？**

1. **来源：**它由 DEIMv2 的 nn.Embedding 层在模型初始化时创建，是检测器自身的参数，不来自 DINOv3、不来自文本编码器，也不是 COCO 预训练类别名称的语义向量。
2. **初始化：**源码显式执行 init.normal_(weight[:-1])，对 0～79 这 80 个真实类别的向量做正态分布随机初始化（PyTorch 默认 mean=0、std=1）。padding_idx=80 指定最后一行为 Padding；PyTorch 的 Embedding 会将该 Padding 行置零，而源码的 weight[:-1] 初始化也不会覆盖它。
3. **是否可学习：**是。nn.Embedding 的权重默认 requires_grad=True，源码没有冻结它，也没有在取出 Embedding 后执行 detach。DN 分支的损失可以沿着 Decoder 反向传播到这张表。在 DEIMv2-X 配置中，优化器参数分组会把未被显式正则分组匹配的 requires_grad 参数补入默认参数组，因此这张表也会交给 AdamW 更新。Padding 行不参与梯度更新。
4. **加载已有权重时：**如果从头创建模型，这张表按上述方式随机初始化；如果加载一个已经训练过的 DEIMv2 检测器 Checkpoint，则会从 Checkpoint 恢复对应参数，而不是每次训练迭代重新随机初始化。

可以把它理解成：模型为每个类别维护一个 256 维的可训练向量。它不是具有自然语言语义的“植物类别描述”，而是通过检测训练任务学出来的类别条件特征。

**类别 ID 如何变成 256 维向量？**

假设 GT 类别 ID 为 17，经过 Label Noise 后实际送入 Embedding 的类别 ID 仍为 17：

~~~python
input_query_class = torch.tensor([[17]])
dn_content = self.denoising_class_embed(input_query_class)
~~~

查表过程等价于：

$$
Q_{DN}=E[17]
$$

输出：

$$
Q_{DN}:[1,1,256]
$$

如果某个标签被扰动为 23，就会改为读取 $E[23]$。所以类别噪声改变的不只是监督标签，也改变了 DN Query 的初始类别条件向量。

源码中变量名叫 input_query_logits / denoising_logits，但此处得到的实际是 **Embedding 特征**，不是分类头输出的 Logits。

### 10.4 Label Noise：类别标签如何扰动？

源码使用：

~~~python
mask = torch.rand_like(
    input_query_class, dtype=torch.float
) < (label_noise_ratio * 0.5)

new_label = torch.randint_like(
    mask, 0, num_classes, dtype=input_query_class.dtype
)

input_query_class = torch.where(
    mask & pad_gt_mask,
    new_label,
    input_query_class
)
~~~

默认：

$$
p=0.5\times0.5=0.25
$$

也就是每个有效 DN 标签有 25% 的概率被抽中并替换为一个随机类别 ID。随机抽到的类别有可能恰好与原类别相同，因此严格来说这是“以 25% 的概率执行随机重采样”，不保证 25% 的标签一定发生类别变化。

Padding 位置由 pad_gt_mask 排除，不会被当作真实 GT 进行标签扰动。

### 10.5 Box Noise：Bounding Box 如何扰动？

GT 框最初使用归一化的：

$$
(cx,cy,w,h)
$$

源码先将它转换成：

$$
(x_1,y_1,x_2,y_2)
$$

然后按照 GT 的宽、高构造扰动幅度：

$$
diff=
\left[
\frac{w}{2},
\frac{h}{2},
\frac{w}{2},
\frac{h}{2}
\right]\times box\_noise\_scale
$$

四条边分别乘以随机符号和随机幅度，再加到原始框上。

源码中正负样本的扰动范围不同：

- Positive DN：随机幅度在 $[0,1)$ 倍的 diff 范围内。
- Negative DN：随机幅度在 $[1,2)$ 倍的 diff 范围内。

所以 Negative DN 的框扰动更强。之后坐标被裁剪到图片范围内，再转换回 cxcywh，最后执行 inverse sigmoid：

$$
R_{DN}^{unact}
=
InverseSigmoid(B_{DN}^{noisy})
$$

得到：

$$
R_{DN}^{unact}:[B,N_{DN},4]
$$

**DN Query 的内容特征和参考框是两条独立输入，不会在生成阶段把 256 维 Embedding 与 4 维坐标直接拼接。**

### 10.6 DN Query 的两部分输入，以及与 Normal Query 的拼接

现在可以完整列出两种 Query 的构成：

| 内容 | Normal Query | DN Query |
|---|---|---|
| Query Content | Top-K Encoder Memory | 类别 ID 查可学习 Embedding 表 |
| Content Shape | $[B,300,256]$ | $[B,N_{DN},256]$ |
| Reference Box | Top-K Anchor + Encoder Box Head | 加噪声的 GT 框 |
| Reference Shape | $[B,300,4]$ | $[B,N_{DN},4]$ |
| 是否来自图像特征 | 是 | 初始 Content 否，进入 Decoder 后通过 Cross-Attention 读取图像特征 |

位置编码在 Decoder 开始时由初始参考框经过 query_pos_head MLP 生成一次，并在各层复用：

$$
Q_{pos}=MLP(R)
$$

所以 DN Query 的 256 维 Content 来自类别 Embedding；4 维初始 Reference Box 则通过位置编码 MLP 生成 256 维的位置特征，并与 Normal Query 的位置编码一起在 Decoder 各层复用。

接下来分别沿 Query 维度（第 1 维）拼接 Content 和 Reference Boxes。源码的拼接顺序是 **DN 在前、Normal 在后**：

$$
Q_{total}
=
Concat(Q_{DN},Q_{normal})
$$

$$
Q_{total}:[B,N_{DN}+300,256]
$$

参考框同样拼接：

$$
R_{total}
=
Concat(R_{DN}^{unact},R_{normal}^{unact})
$$

$$
R_{total}:[B,N_{DN}+300,4]
$$

在 6 个 GT 的示例中：

$$
Q_{total}:[1,492,256]
$$

$$
R_{total}:[1,492,4]
$$

### 10.7 Decoder 到底接收什么？492 个 Query 会不会在 Decoder 内变成 300 个？

不会。**训练时 Decoder 的每一层都处理完整的 492 个 Query；300 个正常 Query 与 192 个 DN Query 的拆分发生在 Decoder 输出之后。**

DEIMv2 调用 Decoder 时，三个最核心的输入是：

| Decoder 参数 | Shape（6 GT 示例） | 含义 |
|---|---|---|
| target | $[1,492,256]$ | DN Content + Normal Content |
| ref_points_unact | $[1,492,4]$ | DN Reference + Normal Reference |
| memory | $[1,8400,256]$ | Encoder 的多尺度图像特征 |

此外还有：

- spatial_shapes：三个特征尺度的空间尺寸，分别为 $80\times80$、$40\times40$、$20\times20$。
- attn_mask：训练时的 Query 注意力掩码，示例 Shape 为 $[492,492]$。
- dn_meta：记录 DN Group 数量、正样本索引和拆分长度。
- 分类 Head、BBox Distribution Head、Query Position MLP 等预测模块。

六层 Decoder 都接收并更新这 492 个 Query。每层的分类输出和框预测都保留完整 Query 维度：

$$
Logits:[6,1,492,80]
$$

$$
Boxes:[6,1,492,4]
$$

分布回归中间结果：

$$
Corners:[6,1,492,132]
$$

其中 132 是 $4\times33$，不是 Query 数量。

### 10.8 Attention Mask：为什么 DN 和 Normal Query 不能完全自由交互？

如果 Normal Query 可以在 Self-Attention 中读取 DN Query，就可能直接获得 DN 分支携带的 GT 条件信息，影响正常检测 Query 的学习。

因此源码构造的 Attention Mask 主要有两类限制：

1. **Normal Query 不能读取 DN Query。** 在 Attention 矩阵中，Normal Query 对应的行、DN Query 对应的列被屏蔽。
2. **不同 DN Group 之间不能互相读取。** 每个 Group 只在自己的组内进行重建学习，避免不同组之间传递信息。

同一 DN Group 内的 Positive 和 Negative Query 可以交互。DN Query 并不是完全不能读取 Normal Query；源码的关键限制是阻止 Normal Query 从 DN 区域读取信息，并隔离不同 DN Group。

![DN Query 的构造、Embedding、拼接、Decoder 与输出拆分](./assets/deimv2-denoising.svg)

### 10.9 Decoder 输出之后：492 如何拆成 192 和 300？

现在回答最容易混淆的问题。

Decoder 并不会把 492 个 Query 压缩成 300 个。它输出 492 个 Query 的预测后，DEIMv2 才使用 dn_meta['dn_num_split']=[N_DN,300] 执行 torch.split()。

以 6 个 GT 的例子：

$$
[6,1,492,80]
\rightarrow
\begin{cases}
[6,1,192,80] & \text{DN}\\
[6,1,300,80] & \text{Normal}
\end{cases}
$$

Bounding Box、分布回归结果和参考框也执行相同拆分。

拆分后两条分支分别计算损失：

**DN 分支：**

- 正样本 DN 的索引和原始 GT 的索引已知。
- 使用 dn_positive_idx 构造直接对应关系，不需要 Hungarian Matching。
- Negative DN 不匹配真实目标，作为分类负样本接受监督。
- DN 分支还会计算各 Decoder 层的辅助损失，以及第一层 Pre 输出的辅助损失。

**Normal 分支：**

- 保留 300 个正常 Query。
- 通过 Hungarian Matching 与真实 GT 建立一对一匹配。
- 计算正常检测分支的 MAL、BBox、Local 等损失。

因此，训练输出最终分成两组：

| 分支 | 分类输出 | 框输出 | 监督方式 |
|---|---|---|---|
| DN | $[B,192,80]$ | $[B,192,4]$ | 已知正样本对应关系，Negative 作为背景 |
| Normal | $[B,300,80]$ | $[B,300,4]$ | Hungarian Matching |

### 10.10 推理阶段为什么只有 300 个 Query？

推理时没有 GT，因此不能构造 DN Query，也不会创建 DN Attention Mask。

此时：

$$
Q_{normal}:[B,300,256]
$$

$$
R_{normal}:[B,300,4]
$$

Decoder 每一层都只处理 300 个 Query，直接得到：

$$
Logits:[6,B,300,80]
$$

$$
Boxes:[6,B,300,4]
$$

推理时不执行 DN 输出拆分，也不执行 Hungarian Matching。

**因此，492 是训练时的示例 Query 数量，300 才是该模型推理时的正常 Query 数量。**


---

## 11. Transformer Decoder：每一层具体做什么？

### 11.1 DEIMv2-X Decoder 配置

官方 X 配置：

~~~yaml
DEIMTransformer:
  hidden_dim: 256
  num_layers: 6
  nhead: 8
  dim_feedforward: 2048
  num_queries: 300
  num_levels: 3
  num_points: [3, 6, 3]
  reg_max: 32
  reg_scale: 4
  use_gateway: True
~~~

主要参数：

| 参数 | 数值 | 含义 |
|---|---:|---|
| Hidden Dimension | 256 | 每个 Query 的特征维度 |
| Decoder Layers | 6 | Decoder 层数 |
| Attention Heads | 8 | Self-Attention 和 Deformable Attention 的 Head 数 |
| Head Dimension | 32 | $256/8$ |
| FFN Dimension | 2048 | SwiGLU 的配置中间维度 |
| Feature Levels | 3 | P3、P4、P5 |
| Sampling Points | [3,6,3] | 每个尺度的采样点数 |
| Queries | 300 | 正常 Query 数量 |
| reg_max | 32 | 每条边的离散分布区间数上限 |
| reg_scale | 4 | 距离解码的尺度参数 |

### 11.2 Decoder Layer 的整体结构

![DEIMv2 Decoder Layer 内部结构](./assets/deimv2-decoder.svg)

每个 Decoder Layer 主要包含：

1. Query Self-Attention。
2. Multi-Scale Deformable Cross-Attention。
3. Gateway 或残差融合。
4. SwiGLU FFN。
5. RMSNorm。

注意源码位置：DEIMv2 实际使用的 TransformerDecoderLayer 定义在 deim_decoder.py，并在其中实现 RMSNorm、SwiGLUFFN 和 Gateway。它从 dfine_decoder.py 复用的是 MSDeformableAttention、LQE、Integral 等组件，不是直接使用 dfine_decoder.py 中的基础 TransformerDecoderLayer。阅读时不要把两个文件里的 Decoder Layer 混为一谈。

与原始 DETR 不同，Cross-Attention 不是让每个 Query 对 8400 个 Token 做完整全局 Attention，而是围绕参考框在不同尺度上采样有限数量的特征点。

### 11.2.1 Decoder 的三个核心输入

在源码的 TransformerDecoder.forward() 中，最重要的三个输入是：

| 参数 | 训练时（6 GT 示例） | 推理时 | 含义 |
|---|---|---|---|
| target | $[B,492,256]$ | $[B,300,256]$ | Query Content |
| ref_points_unact | $[B,492,4]$ | $[B,300,4]$ | 未激活空间的参考框 |
| memory | $[B,8400,256]$ | $[B,8400,256]$ | Encoder 多尺度图像特征 |

此外，spatial_shapes=[[80,80],[40,40],[20,20]] 用于告诉 Deformable Cross-Attention 每一段 Memory 对应哪个尺度。

训练时的 attn_mask 为 $[492,492]$，用于限制 Self-Attention 的信息读取；推理时没有 DN Query，也就不需要这张 DN 掩码。

Decoder 内部根据参考框生成位置特征：

$$
R_0:[B,Q,4]
\xrightarrow{query\_pos\_head}
Q_{pos}:[B,Q,256]
$$

因此，Decoder 不是只接收一个 492×256 的 Tensor。它同时接收 Query Content、Reference Boxes 和图像 Memory；位置编码由初始参考框在 Decoder 内部计算一次，再在各层复用。

### 11.3 第一步：Query Self-Attention

以单张图片、6 个 GT 为例，训练时总 Query 数量为 492。

输入：

$$
Q_{content}:[1,492,256]
$$

Query Position Embedding：

$$
Q_{pos}:[1,492,256]
$$

Self-Attention 的 Q、K 使用：

$$
Q=K=Q_{content}+Q_{pos}
$$

V 使用：

$$
V=Q_{content}
$$

Attention 的主要计算：

$$
Attention(Q,K,V)
=
Softmax\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

这里每个 Head 的维度：

$$
d=32
$$

Self-Attention 的作用是让不同 Query 之间交换信息，使模型能够建模不同目标之间的关系，减少多个 Query 预测同一个目标的倾向。

### 11.4 第二步：Multi-Scale Deformable Cross-Attention

Cross-Attention 的 Query 来自 Decoder 当前层的 Query 特征。

Value 来自前面展平的多尺度 Memory。

对于 X 模型：

$$
Memory:[B,8400,256]
$$

它被拆成三个尺度：

- P3：6400 个位置。
- P4：1600 个位置。
- P5：400 个位置。

然后将 Channel 维度拆成 8 个 Head：

$$
256=8\times32
$$

因此每个尺度的 Value 可以理解为：

- P3：$[B,8,32,6400]$
- P4：$[B,8,32,1600]$
- P5：$[B,8,32,400]$

对于每个 Query，每个 Head 会根据当前参考框预测采样位置和 Attention 权重。

X 模型的采样点配置：

$$
num\_points=[3,6,3]
$$

表示：

- P3 采样 3 个点。
- P4 采样 6 个点。
- P5 采样 3 个点。

每个 Head 总共采样：

$$
3+6+3=12
$$

采样偏移的 Shape 可以表示为：

$$
[B,Q,8,12,2]
$$

Attention 权重：

$$
[B,Q,8,12]
$$

每个采样点通过双线性插值从对应尺度的特征图中取得特征，再根据 Attention 权重进行加权求和。

最终将多个 Head 的结果拼接回：

$$
[B,Q,256]
$$

这样，每个 Query 不需要读取所有 8400 个空间位置，而是根据自己的参考位置，在多尺度特征图上读取少量相关信息。

### 11.5 第三步：Gateway 如何融合 Cross-Attention？

DEIMv2 默认使用 Gateway：

~~~yaml
use_gateway: True
~~~

Gateway 接收两路特征：

- 当前 Query 特征 $X_1$。
- Cross-Attention 输出 $X_2$。

首先拼接：

$$
G=Concat(X_1,X_2)
$$

通过 Linear 层预测两个门控向量：

$$
[g_1,g_2]=Split(\sigma(WG+b))
$$

然后进行加权融合：

$$
X'=RMSNorm(g_1\odot X_1+g_2\odot X_2)
$$

这里的 $g_1$ 和 $g_2$ 都是与隐藏维度相同的向量，而不是一个简单的标量。

它允许模型动态控制保留多少原 Query 信息，以及引入多少来自图像特征的 Cross-Attention 信息。

对于 Pico/Femto/Atto，配置将 use_gateway 设为 False，此时使用普通残差相加和 RMSNorm。

### 11.6 第四步：SwiGLU FFN

原始 Transformer 常见 FFN：

$$
FFN(x)=W_2\sigma(W_1x)
$$

DEIMv2 使用 SwiGLUFFN。

源码核心逻辑：

~~~python
x12 = self.w12(x)
x1, x2 = x12.chunk(2, dim=-1)
hidden = F.silu(x1) * x2
output = self.w3(hidden)
~~~

对于 DEIMv2-X：

$$
D=256
$$

配置：

$$
dim\_feedforward=2048
$$

SwiGLUFFN 的隐藏维度为：

$$
2048/2=1024
$$

因此：

1. 输入：$[B,Q,256]$。
2. W12 输出：$[B,Q,2048]$。
3. Split：两个 $[B,Q,1024]$。
4. SiLU 激活后逐元素相乘。
5. W3 将 1024 维映射回 256 维。

最终输出仍然是：

$$
[B,Q,256]
$$

### 11.7 第五步：RMSNorm

RMSNorm 与 LayerNorm 的区别之一是：RMSNorm 不执行减去均值的操作，而是使用均方根进行缩放。

对于特征向量 $x$：

$$
RMS(x)=
\sqrt{\frac{1}{D}\sum_{i=1}^{D}x_i^2+\epsilon}
$$

归一化结果：

$$
y=\frac{x}{RMS(x)}\odot\gamma
$$

其中 $\gamma$ 是可学习的缩放参数。

它的计算相对简单，适合在 Transformer Decoder 中多次使用。

### 11.8 Query Position Embedding：初始位置编码在 Decoder 层间复用

DEIMv2 的 Query Position Embedding 来自初始参考框：

$$
R_0:[B,Q,4]
\xrightarrow{query\_pos\_head}
Q_{pos}:[B,Q,256]
$$

这里需要区分两个概念：

- Reference Boxes 会随着 Decoder 层数逐步更新。
- Query Position Embedding 在 Decoder 开始时根据初始参考框计算，然后在各层之间复用。

源码中的执行顺序非常明确：

~~~python
ref_points_detach = F.sigmoid(ref_points_unact)
query_pos_embed = query_pos_head(ref_points_detach).clamp(
    min=-10, max=10
)

for i, layer in enumerate(self.layers):
    ref_points_input = ref_points_detach.unsqueeze(2)
    output = layer(
        output,
        ref_points_input,
        value,
        spatial_shapes,
        attn_mask,
        query_pos_embed
    )
    ...
    ref_points_detach = inter_ref_bbox.detach()
~~~

注意：生成 query_pos_embed 的语句位于 Decoder 循环之前，而更新 ref_points_detach 的语句位于循环内部。

因此，DEIMv2-X 的实际过程是：

1. 将初始 Reference Boxes 经过 Sigmoid。
2. 使用 query_pos_head MLP 生成初始 Query Position Embedding。
3. 这份位置编码向量传给每一层 Decoder 使用。
4. 每一层仍会更新用于 Deformable Cross-Attention 的参考框。
5. 但更新后的参考框不会再次送入 query_pos_head 生成新的位置编码。

X 配置的 layer_scale=1，因此不会触发后续层对 query_pos_embed 的尺寸插值，六层使用的是同一份位置编码 Tensor。

所以这里不只是 MLP 参数共享，而是**初始 Query Position Embedding 本身也在 Decoder 层间复用**；逐层更新的是 Cross-Attention 使用的 Reference Points。

---

## 12. Fine-Grained Distribution Refinement（FDR）：边界框如何逐层细化？

### 12.1 为什么不直接回归四个坐标？

普通检测器的 Bounding Box Head 直接输出四个连续数值：

$$
(c_x,c_y,w,h)
$$

D-FINE 风格的设计则把边界框回归转化为离散分布预测。

对每个 Query，模型需要预测四条边的距离分布：

- Left。
- Top。
- Right。
- Bottom。

DEIMv2-X：

$$
reg\_max=32
$$

每条边对应：

$$
reg\_max+1=33
$$

个离散区间。

四条边总共需要：

$$
4\times33=132
$$

个输出值。

因此，BBox Head 输出：

$$
PredCorners:[B,Q,132]
$$

### 12.2 为什么要把回归变成分布？

直接回归一个坐标值时，模型只能给出单一预测。

分布回归则可以表达：

- 某个距离值的可能性。
- 相邻区间之间的不确定性。
- 模型对不同边界位置的置信程度。

模型先输出 33 个 Logits，然后通过 Softmax 得到概率分布：

$$
p_i=Softmax(z)_i
$$

再通过积分得到连续距离：

$$
d=\sum_{i=0}^{32}p_iW(i)
$$

其中 $W(i)$ 是非均匀的 Weighting Function。

### 12.3 非均匀分布区间

这里不是简单地把 0～4 均匀分成 33 份。

源码中的 Weighting Function 使用非均匀区间，使得不同距离范围具有不同的离散间隔。

这样可以让分布在较小距离附近拥有更细的表达能力，同时保留较大距离范围。

具体区间由：

- reg_max
- up
- reg_scale

共同决定。

X 配置：

$$
reg\_max=32
$$

$$
up=0.5
$$

$$
reg\_scale=4
$$

### 12.4 Integral：从 33 维分布得到一个连续距离

对于每条边：

$$
d=\sum_{i=0}^{32}p_iW(i)
$$

四条边分别计算后：

$$
D=[d_l,d_t,d_r,d_b]
$$

因此：

$$
[B,Q,132]
\rightarrow
[B,Q,4]
$$

这里的 Integral 并不是普通的数值积分，而是对离散概率分布求加权期望。

### 12.5 根据参考框恢复 Bounding Box

Encoder Top-K 已经为每个 Query 提供初始参考框。进入 Decoder 后，第一层还会使用 Pre BBox Head 对该参考框进行一次预测修正：

$$
B_{pre}=\sigma\left(Head_{pre}(H_0)+InverseSigmoid(Ref_{enc})\right)
$$

然后将它 detach，作为分布回归各层共用的初始参考框：

$$
Ref_0=B_{pre}.detach(),\qquad Ref_0:[B,Q,4]
$$

后续每一层根据四条边的距离分布预测框的边界。

可以理解为：

$$
Bbox=Decode(Ref_0,D)
$$

其中：

- $Ref_0$：初始参考框。
- $D$：四条边的预测距离。
- Decode：根据参考框的中心和尺寸，把距离转换成最终框坐标。

### 12.6 为什么是逐层 Refinement？

DEIMv2 Decoder 有多层，每层都会产生新的边界分布。

源码中使用上一层的预测分布作为残差累积的一部分：

$$
C_i=Head_i(H_i)+C_{i-1}
$$

这里：

- $H_i$：第 i 层 Query 特征。
- $Head_i$：第 i 层 BBox Distribution Head。
- $C_{i-1}$：前面层累计的分布 Logits。

然后通过 Integral 得到新的距离分布，并生成当前层的框。

每一层更新后的参考框还会 detach 后作为下一层 Deformable Attention 的参考位置。

因此要区分：

- FDR 的分布预测是逐层累积细化的。
- 下一层 Cross-Attention 使用更新后的参考框。
- 用于分布解码的初始参考框在这一过程中保持为初始预测框。

![FDR 从离散分布到 Bounding Box 的细化过程](./assets/deimv2-fdr.svg)

### 12.7 LQE：Location Quality Estimator

DEIMv2 还包含 LQE。

它会读取四条边的预测分布，对每条边取概率最高的若干个区间，并计算统计信息。

LQE 的输入来自：

- 每条边 Top-4 的概率。
- Top-4 概率的均值。

四条边各形成 5 个统计量，拼接后得到 20 维特征，再通过两层 MLP（隐藏维度 64）预测一个质量分数。

四条边合并后形成一个特征，再通过 MLP 预测定位质量分数。

最后将该质量分数加到分类分数上。

需要注意，当前源码中有注释：

~~~python
> 源码注释：`Lqe does not affect the performance here.`
~~~

因此，虽然模块存在于实现中，但不能仅凭模块名称就宣称它一定带来明显的 AP 提升。

---

## 13. Hungarian Matching：Query 如何与 GT 建立一对一关系？

### 13.1 为什么 DEIMv2 仍然需要 Hungarian Matching？

DEIMv2 仍然是端到端集合预测检测器。

模型输出固定数量的 Query，但图片中真实目标数量不固定。

例如：

- 模型输出 300 个 Query。
- 图片中只有 6 个 GT。

训练时必须确定：

- 哪 6 个 Query 分别负责这 6 个 GT？
- 剩余 294 个 Query 应该学习什么？

因此，DEIMv2 仍然使用 Hungarian Matching。

### 13.2 早期训练：传统三项匹配成本

在训练早期，Matcher 使用分类成本、L1 框成本和 GIoU 成本。

分类成本使用 Focal 风格的匹配代价。

边界框 L1 成本：

$$
C_{bbox}(i,j)=
\|\hat b_i-b_j\|_1
$$

GIoU 成本：

$$
C_{giou}(i,j)=
-GIoU(\hat b_i,b_j)
$$

最终：

$$
C_{ij}=
2C_{class}
+5C_{bbox}
+2C_{giou}
$$

然后使用 Hungarian Algorithm 求解总成本最小的一对一分配。

### 13.3 后期训练：切换匹配成本

DEIMv2 的 Matcher 会在训练到指定 Epoch 后切换到新的匹配代价。

新的成本：

$$
C_{ij}=
-score_{ij}\times IoU_{ij}^{\alpha}
$$

默认：

$$
\alpha=4
$$

这会更强调预测框与 GT 的重叠质量，同时考虑预测类别分数。

例如：

| Query | Class Score | IoU | $IoU^4$ | 新匹配成本 |
|---|---:|---:|---:|---:|
| Q1 | 0.90 | 0.50 | 0.0625 | -0.05625 |
| Q2 | 0.70 | 0.80 | 0.4096 | -0.28672 |

虽然 Q1 的分类分数更高，但 Q2 的定位质量明显更好，因此新成本更倾向于选择 Q2。

### 13.4 不同模型什么时候切换 Matcher？

当前官方配置：

| 模型 | matcher_change_epoch |
|---|---:|
| X | 45 |
| L | 50 |
| M | 80 |
| S | 100 |
| Nano | 136 |
| Pico | 450 |
| Femto | 450 |
| Atto | 450 |

这意味着 Matcher 的切换时间不是所有模型共用一个固定值。

### 13.5 Hungarian Matching 是否参与反向传播？

不参与。

Matcher 的 forward 使用 no_grad，计算匹配成本矩阵并返回索引。

真正参与反向传播的是匹配完成后计算的 Loss。

因此：

**Hungarian Matching 负责决定谁和谁匹配，Loss 负责告诉模型预测应该如何改进。**

---

## 14. Matchability-Aware Loss（MAL）：为什么需要匹配质量感知的分类损失？

### 14.1 普通分类损失存在什么问题？

DEIM 使用 Dense O2O 后，训练图片中的目标数量会增加。

例如，一张图片原来有 10 个目标，通过 Mosaic、MixUp 或 Copy-Blend 后，可能包含更多目标。

一对一匹配会让每个 GT 与一个 Query 对应。

但训练早期，某些 Query 的预测框位置可能很差，分类分数却比较高。

如果只把它当成普通正样本进行分类监督，模型可能过度相信定位质量很差的匹配。

MAL 的核心思想是：

**分类监督不仅需要知道类别是否正确，还要考虑当前匹配的定位质量。**

### 14.2 构造分类目标

设匹配到的预测框与 GT 的 IoU 为：

$$
q_i=IoU(\hat b_i,b_i)
$$

MAL 使用 IoU 构造质量目标：

$$
t_i=q_i^\gamma
$$

DEIMv2 的基础配置：

$$
\gamma=1.5
$$

如果某个 Query 匹配到 GT：

- 对应真实类别的目标分数为 $IoU^\gamma$。
- 其他类别的目标分数为 0。

如果 Query 没有匹配到 GT：

- 所有类别的目标分数都为 0。

### 14.3 MAL 的权重

设预测概率为：

$$
p=\sigma(z)
$$

其中 $z$ 是分类 Logit。

源码中的权重：

$$
w=p^\gamma(1-y)+y
$$

其中 $y$ 是类别 One-Hot 标签。

所以：

- 正确类别的权重为 1。
- 负类别的权重为预测概率的 $\gamma$ 次方。

对于高置信度负样本，模型会给予更高惩罚；对于低置信度负样本，惩罚相对较小。

### 14.4 MAL 损失

使用带权重的 Binary Cross Entropy：

$$
L_{MAL}=
-\sum_{q,c}
w_{q,c}
\left[
t_{q,c}\log p_{q,c}
+
(1-t_{q,c})\log(1-p_{q,c})
\right]
$$

实际源码使用 BCEWithLogits，并对类别维度求平均，再对 Query 求和，结合 Query 数量和 GT 数量进行归一化。

### 14.5 一个重要的源码细节：alpha 与 mal_alpha

基础配置中有：

~~~yaml
gamma: 1.5
alpha: 0.75
~~~

但 MAL 的实现使用的是 mal_alpha 参数，而不是直接使用 alpha。

当前配置没有设置 mal_alpha，因此它为 None，MAL 的权重计算不会额外乘以 alpha。

这说明不能只看 YAML 中有一个 alpha，就认为它一定参与 MAL 的最终计算。要结合实际 Loss 源码确认。

---

## 15. FGL 与 DDF：如何进一步提升 Bounding Box 定位质量？

### 15.1 为什么还需要 Local Loss？

MAL 主要关注分类与匹配质量。

L1 和 GIoU 负责框坐标的基本回归。

但 D-FINE 的设计认为，直接对最终框坐标计算损失，无法充分利用边界分布内部的信息。

因此 DEIMv2 在主力模型中还使用：

- Fine-Grained Localization Loss（FGL）。
- Decoupled Distillation Focal Loss（DDF）。

论文把这两项统称为 Local Loss。

### 15.2 FGL：Fine-Grained Localization Loss

FGL 直接监督四条边的离散分布。

前面已经知道，每条边有 33 个离散区间。

假设真实距离为 $d^*$，它通常不会恰好落在某一个离散区间中心。

因此需要找到相邻的两个区间：

$$
d_l\leq d^*\leq d_r
$$

然后计算：

$$
L_{FGL}
=
w_l CE(z,d_l)
+
w_r CE(z,d_r)
$$

其中：

- $CE(z,d_l)$：预测分布对左侧区间的交叉熵。
- $CE(z,d_r)$：预测分布对右侧区间的交叉熵。
- $w_l,w_r$：根据真实距离在两个区间之间的位置计算的插值权重。

此外，FGL 还会结合匹配框的 IoU 作为质量权重。

这样不仅监督最终框的位置，也直接监督模型预测的四条边分布。

### 15.3 DDF：Decoupled Distillation Focal Loss

DDF 是一种 Decoder 内部的定位分布自蒸馏。

它将最后一层 Decoder 的预测分布作为 Teacher，将中间层的预测分布作为 Student。

例如 X 有六层 Decoder：

- Layer 1：Student。
- Layer 2：Student。
- Layer 3：Student。
- Layer 4：Teacher。

Teacher 分布在计算损失时会 detach，不参与梯度传播。

使用温度参数：

$$
T=5
$$

分布蒸馏的核心形式：

$$
L_{DDF}
=
T^2
KL\left(
p_t
\|
p_s
\right),\qquad
p_s=Softmax\left(\frac{z_s}{T}\right),\quad
p_t=Softmax\left(\frac{z_t}{T}\right)
$$

其中：

- $z_s$：中间层的 Student 分布 Logits。
- $z_t$：最终层的 Teacher 分布 Logits。
- $p_s$：Student 的温度 Softmax 分布。
- $p_t$：Teacher 的温度 Softmax 分布。
- $T$：温度参数。

源码使用 KLDivLoss(student log-softmax, teacher softmax)，因此数学方向是 $KL(p_t\|p_s)$，即让 Student 分布逼近 Teacher 分布。DDF 主要在带有 Teacher Distribution 的中间层辅助输出上计算，最后一层作为 Teacher，不对自己计算 DDF。

DDF 还会区分匹配 Query 和未匹配 Query：

- 对匹配 Query，使用定位 IoU 作为权重。
- 对未匹配 Query，使用 Teacher 分类置信度作为权重。

最后通过正负样本数量的平衡系数进行组合，避免某一类 Query 数量过多而主导蒸馏损失。

### 15.4 为什么 DDF 只在中间层计算？

最后一层是 Teacher，不需要再让它蒸馏自己。

因此 DDF 主要用于中间 Decoder Layer 的辅助输出。

FGL 则可以对主输出和中间层辅助输出计算。

### 15.5 多层 Decoder 的匹配集合如何处理？

DEIMv2 的 Criterion 不只是对最后一层做 Hungarian Matching。

它还会分别计算：

- 最后 Decoder Layer 的匹配。
- 每个中间 Decoder Layer 的匹配。
- 初始 Pre Output 的匹配。
- Encoder Top-K Output 的匹配。

对于 boxes 和 local loss，默认会使用一个跨层的统一匹配集合（use_uni_set=True）。

源码会将不同层的匹配结果合并，再按同一个预测 Query 被匹配到某个 GT 的频次进行整理，形成更稳定的匹配集合。

而 MAL 的分类监督仍然使用各自输出对应的匹配关系。

### 15.6 完整损失函数

DEIMv2 基础配置：

~~~yaml
weight_dict:
  loss_mal: 1
  loss_bbox: 5
  loss_giou: 2
  loss_fgl: 0.15
  loss_ddf: 1.5

losses: ['mal', 'boxes', 'local']
~~~

因此主损失可以写成：

$$
\boxed{
L=
1.0L_{MAL}
+5L_{L1}
+2L_{GIoU}
+0.15L_{FGL}
+1.5L_{DDF}
}
$$

需要注意：

1. 这是整个训练目标中五类损失的基础权重，不表示五项都会在最后一层主输出上同时计算。
2. 最后一层主输出计算 MAL、L1、GIoU 和 FGL；DDF 主要在带有最终层 Teacher Distribution 的中间层辅助输出上计算。
3. 实际训练还会包含 Decoder Auxiliary、Encoder Auxiliary、Pre Output 和 Denoising Output 的辅助损失。
4. Pico、Femto、Atto 不使用 FGL 和 DDF，只使用 MAL 与 Boxes Loss。
5. Nano 仍然使用 Local Loss。

论文的损失描述列出了五项组成，但公式排版中只显式列出 MAL、FGL、DDF 三项。本文采用官方基础配置中的完整权重字典解释实际实现。

![DEIMv2 匹配与损失计算流程](./assets/deimv2-matching-loss.svg)

---

## 16. DEIMv2 的完整前向传播与反向传播：梯度如何流动？

### 16.1 前向传播完整流程

以 DEIMv2-X、640 输入、Batch Size=1、图片中 6 个 GT 为例。

**第一步：输入图片**

$$
X:[1,3,640,640]
$$

**第二步：DINOv3 ViT-Small+**

三个选中 Block 输出：

$$
[1,1600,384]
$$

**第三步：STA**

语义特征与局部细节融合，得到：

- P3：$[1,256,80,80]$
- P4：$[1,256,40,40]$
- P5：$[1,256,20,20]$

**第四步：HybridEncoder**

对 P5 的 400 个 Token 做 Transformer Encoder，再执行 FPN + PAN。

输出仍然是三个尺度：

- P3：$[1,256,80,80]$
- P4：$[1,256,40,40]$
- P5：$[1,256,20,20]$

**第五步：Flatten**

$$
Memory:[1,8400,256]
$$

**第六步：Anchor Generation 与 Encoder 分类**

每个特征位置生成一个 Anchor：

$$
Anchors:[1,8400,4]
$$

分类头对所有位置预测类别：

$$
enc\_logits:[1,8400,80]
$$

**第七步：Top-K，然后才执行 Encoder Box Head**

分类分数 Top-K 选择 300 个位置：

$$
TopK\_Memory:[1,300,256]
$$

$$
TopK\_Anchors:[1,300,4]
$$

只对 Top-K Memory 执行 Encoder Box Head，得到：

$$
enc\_bbox\_delta:[1,300,4]
$$

与 Top-K Anchor 在 inverse-sigmoid 空间相加，得到初始参考框：

$$
R_{normal}:[1,300,4]
$$

默认 learn_query_content=False，因此：

$$
Q_{normal}=TopK\_Memory.detach()
:[1,300,256]
$$

**第八步：从 GT 构造 DN Query**

当前图片有 6 个 GT，num_denoising=100：

$$
G=\lfloor100/6\rfloor=16
$$

$$
N_{DN}=2\times6\times16=192
$$

类别 ID 经过随机扰动后，查找可学习的 denoising_class_embed 表：

$$
E:[81,256]
$$

$$
Q_{DN}:[1,192,256]
$$

GT 框经过位置扰动和 inverse sigmoid：

$$
R_{DN}^{unact}:[1,192,4]
$$

**第九步：分别拼接 Query Content 与 Reference Boxes**

$$
Q_{total}=Concat(Q_{DN},Q_{normal})
:[1,492,256]
$$

$$
R_{total}=Concat(R_{DN},R_{normal})
:[1,492,4]
$$

同时构造：

$$
attn\_mask:[492,492]
$$

**第十步：六层 Transformer Decoder**

训练时每一层都处理 492 个 Query。以每层预测为例：

- Query 特征：$[1,492,256]$
- 分类 Logits：$[1,492,80]$
- BBox Distribution：$[1,492,132]$
- 解码后的 Bounding Box：$[1,492,4]$

六层堆叠后，分类输出为 $[6,1,492,80]$，框输出为 $[6,1,492,4]$。

**第十一步：Decoder 输出后拆分 DN 和 Normal**

使用 [192,300] 在 Query 维度拆分：

$$
DN\_Logits:[6,1,192,80]
$$

$$
Normal\_Logits:[6,1,300,80]
$$

框和分布结果也以同样方式拆分。Normal 分支进入 Hungarian Matching；DN 分支通过已知的正样本索引与 GT 对应，不需要 Hungarian Matching。

**第十二步：计算 Loss 并反向传播**

Normal 与 DN 分支分别计算监督损失，再加上 Encoder、Pre 和 Decoder 等辅助损失，最终反向传播更新模型参数。


### 16.2 反向传播从哪里开始？

前向传播结束后，DEIMCriterion 根据输出和 GT 计算各项损失：

- MAL。
- L1。
- GIoU。
- FGL。
- DDF。
- Decoder Auxiliary Loss。
- Encoder Auxiliary Loss。
- Denoising Loss。

将所有损失组合后，得到最终训练目标：

$$
L_{total}=\sum_i \lambda_iL_i
$$

然后执行：

~~~python
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
optimizer.step()
~~~

### 16.3 哪些模块可以收到梯度？

DEIMv2-X 的 finetune=True，因此以下模块都可以参与训练：

- DINOv3 Backbone。
- STA 的 Spatial Prior CNN。
- STA 的 Convolution Projection。
- HybridEncoder。
- DEIM Transformer Decoder。
- 分类 Head。
- Bounding Box Distribution Head。

但是，不是所有中间操作都需要梯度。

例如：

- Hungarian Matching 在 no_grad 下执行。
- Top-K 的索引选择是离散操作。
- 初始 Query Content 使用 detach。
- 参考框在逐层更新时会 detach。
- DDF 的 Teacher 分布使用 detach。

这些操作不会切断整个模型的梯度，因为 Decoder 仍然通过原始 Memory 的 Cross-Attention 路径获得特征梯度，其他可微分计算也仍然正常反向传播。

### 16.4 为什么 Hungarian Matching 不需要反向传播？

Hungarian Matching 只返回匹配索引：

$$
indices=(src\_idx,tgt\_idx)
$$

它不需要学习参数，也不需要梯度。

真正需要梯度的是：

- 分类预测 Logits。
- Bounding Box 预测。
- 分布回归 Logits。
- 各项辅助损失。

因此，匹配算法负责确定监督关系，Loss 负责产生梯度。

### 16.5 完整的反向传播路径

![DEIMv2 前向与反向传播路径](./assets/deimv2-forward-backward.svg)

---

## 17. DEIMv2 的完整训练流程

### 17.1 数据增强：为什么要使用 Dense O2O？

传统的一对一检测训练中，一张图片有多少个 GT，就最多产生多少个正向匹配。

如果一张图片只有 5 个目标，那么即使模型输出 300 个 Query，也只有 5 个 Query 能与 GT 一对一匹配。

DEIM 的 Dense O2O 思路是：

**通过数据增强增加一张训练图片中的目标数量，从而增加一对一监督的数量。**

注意，它并不是把最终训练方式改成普通 One-to-Many Matching，而是通过增强增加训练图片中的 GT 数量，同时保留一对一匹配。

### 17.2 Mosaic

Mosaic 将多张图片组合成一张训练图片。

这样能够：

- 增加单张训练图中的目标数量。
- 改变目标的尺度和位置。
- 增加背景和目标组合的多样性。

官方主力模型配置中，Mosaic 概率为 0.5；Atto 为 0.3。

### 17.3 MixUp

MixUp 将两张图片按比例混合：

$$
I=\lambda I_1+(1-\lambda)I_2
$$

同时合并两张图片的标签。

官方 S/M/L/X/Nano 使用 MixUp，概率为 0.5。

Pico/Femto/Atto 不使用 MixUp。

### 17.4 Copy-Blend

Copy-Blend 是 DEIMv2 对 Dense O2O 的对象级扩展。

它不是简单地把两张图片整体混合，而是从源图像中选择目标区域，再将目标内容融合到另一张图像中。

大致流程：

1. 从源图像的标注中选择目标。
2. 根据 Bounding Box 裁剪目标区域。
3. 可选地扩展裁剪区域。
4. 将裁剪内容放置到目标图像。
5. 使用 Alpha Blending 融合。
6. 将新增目标的标签加入目标图像。

与传统 Copy-Paste 相比，Copy-Blend 不只是覆盖目标区域，而是将新对象与目标图像进行融合。

需要区分论文描述与源码实现：

- 论文将它描述为添加不带背景的新对象。
- 当前源码主要依据 Bounding Box 裁剪矩形区域，并进行混合。
- 这并不等同于使用实例 Mask 精确抠出目标；如果 Bounding Box 中包含背景，裁剪区域也可能带入部分背景。

官方基础配置中，Copy-Blend 会使用 area_threshold、num_objects、with_expand 和 expand_ratios 等参数控制对象选择和裁剪范围。

### 17.5 各模型的数据增强配置

| 模型 | Mosaic 概率 | MixUp 概率 | Copy-Blend 概率 | Local Loss |
|---|---:|---:|---:|---|
| X | 0.5 | 0.5 | 0.5 | 使用 |
| L | 0.5 | 0.5 | 0.5 | 使用 |
| M | 0.5 | 0.5 | 0.5 | 使用 |
| S | 0.5 | 0.5 | 0.5 | 使用 |
| Nano | 0.5 | 0.5 | 0.4 | 使用 |
| Pico | 0.5 | 0 | 0 | 不使用 |
| Femto | 0.5 | 0 | 0 | 不使用 |
| Atto | 0.3 | 0 | 0 | 不使用 |

### 17.6 优化器与学习率

DEIMv2 使用 AdamW。

以 X 为例：

| 参数 | 配置 |
|---|---:|
| Optimizer | AdamW |
| Base Learning Rate | $5\times10^{-4}$ |
| Backbone Learning Rate | $1\times10^{-5}$ |
| Weight Decay | $1.25\times10^{-4}$ |
| Betas | (0.9, 0.999) |
| Scheduler | Flat Cosine |
| Warmup Iterations | 2000 |
| Total Config Epochs | 58 |
| No-Aug Epochs | 8 |

这里 Backbone 的学习率明显低于新增加的 STA、Encoder 和 Decoder 模块。

这样可以在保留预训练视觉表征的同时，让检测器新模块更快适应目标检测任务。

### 17.7 论文 Epoch 与 YAML epoches 为什么不一样？

论文 Table 2 中报告的 Epoch 数：

| 模型 | 论文 Epoch |
|---|---:|
| X | 50 |
| L | 60 |
| M | 90 |
| S | 120 |
| Nano | 148 |
| Pico/Femto/Atto | 468 |

而当前 YAML 中的 epoches：

| 模型 | YAML epoches | 最后 No-Aug 阶段 | 主要增强训练阶段 |
|---|---:|---:|---:|
| X | 58 | 8 | 50 |
| L | 68 | 8 | 60 |
| M | 102 | 12 | 90 |
| S | 132 | 12 | 120 |
| Nano | 160 | 12 | 148 |
| Pico/Femto/Atto | 500 | 32 | 468 |

所以论文表格和 YAML 的数字看起来不同，是因为配置中还包含最后的无增强训练阶段。

不能只看 epoches 字段就把它和论文中的 Epoch 数直接等同。

### 17.8 完整训练流程

![DEIMv2 完整训练流程](./assets/deimv2-training-pipeline.svg)

训练阶段每个 Iteration 的主要步骤：

1. 读取图片和 COCO 标注。
2. 执行数据增强。
3. 前向传播。
4. 生成 Encoder 候选。
5. Top-K Query Selection。
6. 构造 Denoising Query。
7. Decoder 预测类别和框。
8. Hungarian Matching。
9. 计算 MAL、L1、GIoU、FGL、DDF。
10. 计算辅助输出损失。
11. 反向传播。
12. 梯度裁剪。
13. AdamW 更新参数。
14. EMA 更新模型权重。

---

## 18. DEIMv2 的推理流程：训练完成后如何检测目标？

### 18.1 推理阶段和训练阶段有什么不同？

推理阶段：

- 不需要 GT。
- 不执行 Hungarian Matching。
- 不生成 Denoising Query。
- 不计算 Loss。
- 不执行反向传播。

只保留正常的检测路径。

输入：

$$
X:[B,3,640,640]
$$

经过 Backbone、Encoder 和 Decoder，输出：

$$
pred\_logits:[B,300,80]
$$

$$
pred\_boxes:[B,300,4]
$$

### 18.2 分类分数如何计算？

基础配置：

~~~yaml
use_focal_loss: True
~~~

因此模型使用 Sigmoid，而不是 Softmax。

$$
Scores=\sigma(pred\_logits)
$$

对于 80 类 COCO，分类输出的最后一维就是 80，而不是额外增加一个 no-object 类别通道。未匹配 Query 在训练时通过全零类别目标接受负样本监督。

每个 Query 对每个类别都有一个独立的分数。

### 18.3 Top-K 后处理

PostProcessor 默认：

~~~yaml
num_top_queries: 300
~~~

将所有 Query 的类别分数展平：

$$
[B,300,80]
\rightarrow
[B,24000]
$$

然后选择分数最高的 300 个类别预测。

每个展平索引可以反推出：

- 类别 ID。
- 对应的 Query ID。

然后根据 Query ID 取出对应 Bounding Box。

因此，后处理输出的 300 个结果是类别分数最高的 300 个 Query-Class 组合。

### 18.4 Bounding Box 坐标还原

模型输出归一化的 $cxcywh$：

$$
[c_x,c_y,w,h]
$$

首先转换为：

$$
[x_1,y_1,x_2,y_2]
$$

再根据原始图片尺寸进行缩放，得到像素坐标。

### 18.5 推理是否需要 NMS？

不需要传统 NMS。

DEIMv2 采用端到端集合预测和一对一训练监督，推理阶段通过 Top-K 选择结果，而不是先生成大量重复框再通过 NMS 抑制。

但要注意：

**无 NMS 不代表模型输出的每一个框都一定正确，也不代表后处理完全不存在。**

实际应用仍然可以根据置信度阈值过滤低分结果。

![DEIMv2 推理完整流程](./assets/deimv2-inference.svg)

---

## 19. DEIMv2-X 完整 Tensor Shape 汇总

以下表格以 DEIMv2-X、80 类、640 输入、Batch Size=1，以及当前图片 6 个 GT 为例。注意：训练时存在 DN Query，推理时没有。

$$
X:[1,3,640,640]
$$

| 阶段 | 模块 | Tensor Shape | 说明 |
|---|---|---|---|
| 1 | Input | $[1,3,640,640]$ | RGB 图片 |
| 2 | DINOv3 Patch Embedding | $[1,1600,384]$ | 40×40 Patch |
| 3 | DINOv3 Blocks | 3 × $[1,1600,384]$ | 选取三个中间层 |
| 4 | Semantic Resize | $[1,384,80,80]$ / $[1,384,40,40]$ / $[1,384,20,20]$ | P3 / P4 / P5 |
| 5 | Spatial Prior | $[1,128,80,80]$ / $[1,256,40,40]$ / $[1,256,20,20]$ | CNN 细节特征 |
| 6 | STA Fusion | $[1,256,80,80]$ / $[1,256,40,40]$ / $[1,256,20,20]$ | 三尺度融合 |
| 7 | HybridEncoder | 三个尺度 Shape 不变 | P5 Transformer + FPN/PAN |
| 8 | Flatten | $[1,8400,256]$ | 多尺度 Memory |
| 9 | Anchor Generation | $[1,8400,4]$ | 每个位置一个参考框 |
| 10 | Encoder Classification | $[1,8400,80]$ | 对全部 8400 个位置分类 |
| 11 | Top-K Indices | $[1,300]$ | 根据每个位置最高类别分数选 300 个 |
| 12 | Top-K Memory / Anchors | $[1,300,256]$ / $[1,300,4]$ | Gather 选中位置 |
| 13 | Encoder Box Head | $[1,300,4]$ | **只对 Top-K 的 300 个位置预测框修正量** |
| 14 | Normal Query / Reference | $[1,300,256]$ / $[1,300,4]$ | 默认 Content 使用 detach 后的 Top-K Memory |
| 15 | DN Class Embedding Table | $[81,256]$ | 80 个类别 + 1 个 Padding 行 |
| 16 | DN Content / Reference | $[1,192,256]$ / $[1,192,4]$ | 6 GT、16 Groups、正负各 96 个 |
| 17 | Decoder Input（训练） | $[1,492,256]$ + $[1,492,4]$ | DN 在前，Normal 在后 |
| 18 | Decoder Memory | $[1,8400,256]$ | 图像特征，供 Cross-Attention 读取 |
| 19 | Decoder Output（训练） | $[6,1,492,80]$ / $[6,1,492,4]$ | 六层分类与框预测 |
| 20 | BBox Distribution | $[6,1,492,132]$ | 每个 Query 的 4×33 分布 Logits |
| 21 | Split DN / Normal | $[6,1,192,80]$ + $[6,1,300,80]$ | 在 Decoder 输出后拆分 |
| 22 | Normal Prediction | $[1,300,80]$ / $[1,300,4]$ | 正常检测分支最终输出 |
| 23 | DN Prediction | $[6,1,192,80]$ / $[6,1,192,4]$ | 训练辅助分支，计算 DN Loss |

推理阶段没有 GT，因此没有 DN Embedding 查表、DN Reference 和 DN Attention Mask：

$$
Q_{inference}=300
$$

Decoder 输入：

$$
target:[1,300,256]
$$

$$
ref\_points:[1,300,4]
$$

$$
memory:[1,8400,256]
$$

推理时不需要 Split DN，Decoder 直接输出 300 个正常 Query 的分类和框预测，再交给 PostProcessor。


## 20. 实验结果：DEIMv2 的性能到底如何？

### 20.1 八种模型的 COCO 结果

以下采用官方仓库 Model Zoo 的参数量、AP 和 2026-10-22 修正后的 GFLOPs。

| 模型 | 输入 | 参数量 | GFLOPs | Latency (ms) | COCO AP |
|---|---:|---:|---:|---:|---:|
| X | 640 | 50.26M | 200.0 | 13.75 | 57.8 |
| L | 640 | 32.18M | 144.5 | 10.47 | 56.0 |
| M | 640 | 18.11M | 84.1 | 8.80 | 53.0 |
| S | 640 | 9.71M | 49.5 | 5.78 | 50.9 |
| Nano | 640 | 3.57M | 6.8 | 2.32 | 43.0 |
| Pico | 640 | 1.51M | 5.2 | 2.13 | 38.5 |
| Femto | 416 | 0.96M | 1.7 | 1.45 | 31.0 |
| Atto | 320 | 0.49M | 0.8 | 1.10 | 23.8 |

Latency 为作者仓库 Model Zoo 报告值。README 的模型表格没有在同一位置完整列出硬件、精度和引擎版本等测试条件，因此不能将这些数字当成跨硬件的严格公平比较。

### 20.2 为什么论文中的 FLOPs 与官方仓库不同？

这是 DEIMv2 一个需要特别注意的版本问题。

官方仓库在 2026-10-22 更新说明中明确指出：

之前使用的 FLOPs 统计工具遗漏了 Attention FLOPs，因此原先的 GFLOPs 统计不完整，之后修正了计算逻辑。

例如：

| 模型 | 论文表格旧 GFLOPs | 官方仓库修正值 |
|---|---:|---:|
| S | 约 25.6 | 49.5 |
| M | 约 52.2 | 84.1 |
| L | 约 96.3 | 144.5 |
| X | 约 151.6 | 200.0 |

因此，在比较 DEIMv2 的计算量时，应优先使用官方仓库修正后的数值，并说明统计口径。

参数量没有因为这次 FLOPs 统计修正而发生同等变化。

### 20.3 与 DEIM 的对比

论文 Table 3：

| 模型 | DEIM AP | DEIMv2 AP | DEIM AP_S | DEIMv2 AP_S |
|---|---:|---:|---:|---:|
| S | 49.0 | 50.9 | 30.4 | 31.4 |
| M | 52.7 | 53.0 | 35.3 | 34.2 |
| L | 54.7 | 56.0 | 36.9 | 37.5 |
| X | 56.5 | 57.8 | 38.8 | 39.2 |

从结果可以看到：

- DEIMv2 在总体 AP 上优于对应的 DEIM 模型。
- DINOv3 路线对中、大目标的收益更明显。
- 小目标 AP 的提升并不稳定，M 模型甚至略有下降。

### 20.4 DINOv3 的收益主要来自哪里？

论文指出，DINOv3 带来的主要提升集中在中、大目标。

以 S 为例：

| 指标 | DEIM-S | DEIMv2-S |
|---|---:|---:|
| AP | 49.0 | 50.9 |
| AP_S | 30.4 | 31.4 |
| AP_M | 52.6 | 55.3 |
| AP_L | 65.7 | 70.3 |

可以看到，中目标和大目标的提升明显高于小目标。

这说明：

**DINOv3 的强语义表达并不等同于天然具备极强的小目标定位能力。**

论文也指出，DINOv3 更擅长捕获全局语义，但细粒度细节表达仍然存在挑战。

### 20.5 轻量模型的结果

DEIMv2-Pico：

- 参数量约 1.51M。
- COCO AP 38.5。
- 与 YOLOv10-N 的 AP 相近，但参数量更少。

DEIMv2-Atto：

- 参数量约 0.49M。
- COCO AP 23.8。

这些模型的意义在于提供非常小的模型规模，而不是在所有任务中都超过大型 DINOv3 路线。

### 20.6 论文实验能够证明什么，不能证明什么？

论文的 COCO 结果说明：

- DINOv3 能够有效适配实时 DETR 检测器。
- STA 能够把 ViT 特征转换为多尺度检测特征。
- 多种规格能够覆盖从轻量到高精度的不同算力预算。
- Copy-Blend 和 Efficient Decoder 是整体设计的一部分。

但不能据此直接推出：

- DINOv3 对任何领域都一定优于 CNN。
- DEIMv2 一定适合所有密集小目标检测任务。
- AP 提升一定来自某一个单独模块。
- FLOPs 更低就一定推理更快。
- COCO 上的 AP 可以直接代表农业、工业或遥感任务的效果。

---

## 21. DEIMv2 相较已有方法真正改变了什么？

### 21.1 相较原始 DETR

- Query 不再只是固定的可学习 Embedding，而是从 Encoder Top-K 候选中初始化。
- 引入多尺度特征。
- 使用 Multi-Scale Deformable Cross-Attention。
- 使用 Denoising Query。
- 使用 FDR 进行边界框分布细化。
- 训练损失和匹配策略更复杂。

### 21.2 相较 RT-DETR / RT-DETRv2

DEIMv2 沿用实时 DETR 的整体结构，但主要改动集中在：

- 使用 DINOv3 + STA 的 Backbone 路线。
- 为超轻量模型提供 HGNetv2 分支。
- 使用 DEIM 的 Dense O2O 和 MAL。
- 使用 Copy-Blend 增强。
- 对 Decoder 使用 SwiGLU、RMSNorm 和 Gateway；初始 Query Position Embedding 在各层复用。
- 继承 D-FINE 风格的分布式定位细化。

### 21.3 相较 DEIM

DEIM 的主要贡献集中在训练策略：

- Dense O2O。
- MAL。

DEIMv2 在此基础上进一步加入：

- DINOv3 Backbone。
- STA。
- Efficient Decoder。
- Copy-Blend。

因此，DEIMv2 不是对 DEIM 的简单加深或加宽，而是同时改进 Backbone、特征适配、Decoder 和训练增强。

### 21.4 相较 D-FINE

DEIMv2 使用了 D-FINE 风格的分布回归与定位损失，但其核心研究重点并不等同于 D-FINE。

D-FINE 的核心研究问题是重新定义 DETR 的边界框回归任务；DEIMv2 的核心研究问题是如何把 DINOv3 适配到实时目标检测框架，并兼顾轻量模型。

---

## 22. DEIMv2 的局限性与实际应用分析

### 22.1 小目标并不是 DINOv3 路线的明显优势

DEIMv2 的论文结果已经说明，DINOv3 路线对中、大目标的提升更加明显，小目标 AP 的提升相对有限。

这和 DINOv3 的特征特点有关：

- ViT Patch Size 为 16。
- 原生 Patch 特征在空间上比较粗。
- STA 通过插值和 CNN 局部细节分支改善多尺度表达。
- 但插值本身不会恢复已经丢失的原始图像细节。

因此，STA 不能被理解为一个能够自动解决极小目标检测问题的模块。

### 22.2 300 个 Query 对密集目标数量有什么影响？

DEIMv2-X 默认：

$$
num\_queries=300
$$

训练时正常 Query 与 GT 一对一匹配。

如果一张图片中有 300 个真实目标，300 个 Query 已经全部处于匹配容量上限。

如果图片中目标数量超过 300，正常 Query 数量就不足以为每个 GT 分配一个独立 Query。

这并不意味着所有 300 个目标都一定能正确检出；Query 数量只是模型能够输出的预测槽位上限之一。

对于密集目标任务，需要特别关注：

- 每张图片的目标数量分布。
- Query 数量是否足够。
- 输入分辨率是否能保留目标信息。
- 是否需要切图或滑窗检测。
- 是否需要修改 num_queries。
- 数据增强后单图目标数量是否过高。

### 22.3 5–10 px 目标对 ViT-Small+/16 意味着什么？

以 $640\times640$ 输入为例，DINOv3 ViT-Small+/16 的一个 Patch 对应原图：

$$
16\times16
$$

如果目标只有 5–10 px，那么它的宽、高都可能小于一个 Patch 的边长。

虽然 STA 还有 CNN 局部细节路径，但最终输出的检测特征仍然主要是：

- P3/8。
- P4/16。
- P5/32。

因此，目标可能在 Backbone 的早期下采样过程中已经损失大量空间信息。

### 22.4 对 1220×1024 的田间图片有什么影响？

如果将 $1220\times1024$ 图片直接缩放到 $640\times640$，宽、高缩放比例不同。

宽方向：

$$
s_w=\frac{640}{1220}\approx0.525
$$

高方向：

$$
s_h=\frac{640}{1024}=0.625
$$

原始 5–10 px 目标会变为：

- 宽方向约 2.6–5.3 px。
- 高方向约 3.1–6.3 px。

这对 ViT-Small+/16 是非常困难的情况。

因此，不能只因为 DEIMv2-X 使用了 DINOv3，就认为它一定比 YOLO 或其他 CNN 检测器更适合这种小目标任务。

### 22.5 如果提高输入分辨率，需要修改什么？

不能只修改训练 Transform 中的 Resize。

还需要同步检查：

1. eval_spatial_size。
2. HybridEncoder 的位置编码缓存。
3. DEIMTransformer 的 Anchor 缓存。
4. 训练和验证的图片尺寸。
5. 显存和 Batch Size。
6. Decoder 的多尺度特征长度。
7. ONNX / TensorRT 是否支持对应动态尺寸。

例如，将输入提高到 $960\times960$：

- ViT Patch 网格变成 $60\times60$。
- P3 变成 $120\times120$。
- P4 变成 $60\times60$。
- P5 变成 $30\times30$。

多尺度 Token 总数：

$$
120^2+60^2+30^2=18900
$$

相比 640 输入的 8400 个 Token，数量增加超过一倍。

因此，提高分辨率会明显增加计算和显存开销。

### 22.6 对密集植物检测的初步判断

结合模型结构和论文实验，可以得出以下判断：

- DINOv3 的语义特征有价值，但论文没有证明它能显著解决极小目标问题。
- STA 的 CNN 分支可以补充局部细节，但输出尺度仍从 1/8 开始，没有原生 P2/4 检测头。
- 300 个 Query 对每张图片 300 株目标的场景已经接近容量上限。
- Copy-Blend 可以增加训练目标数量，但增强策略需要保证新目标的标签位置和图像内容一致。
- 提高输入分辨率或采用切图方案，可能比单纯换更大的 Backbone 更直接，但需要重新验证训练和部署成本。

如果要把 DEIMv2 用于 5–10 px、每图 50–300 株的植物检测任务，建议先做以下对照实验：

1. DEIMv2-S 与 DEIMv2-X。
2. 640 与 960 输入。
3. 原始整图与滑窗切图。
4. 默认 300 Query 与增加 Query 数量。
5. 默认 P3/P4/P5 与增加 P2/4 特征路径。
6. 默认增强与针对密集植物的 Copy-Blend 策略。

这些是基于模型结构的实验建议，不是论文已经验证的结论。

---

## 23. 如何阅读 DEIMv2 官方源码？

建议按照真实数据流阅读，不必从仓库第一个文件开始逐行看。

### 23.1 模型入口

| 文件 | 主要内容 |
|---|---|
| engine/backbone/dinov3_adapter.py | DINOv3STAs、SpatialPriorModulev2 |
| engine/backbone/vit_tiny.py | ViT-Tiny / Tiny+ |
| engine/backbone/hgnetv2.py | HGNetv2 Backbone |
| engine/deim/hybrid_encoder.py | HybridEncoder、FPN、PAN、RepNCSPELAN5 |
| engine/deim/lite_encoder.py | LiteEncoder、GAP_Fusion |
| engine/deim/deim_decoder.py | DEIMTransformer、Query Selection、Decoder |
| engine/deim/dfine_decoder.py | Deformable Attention、Integral、LQE 等 |
| engine/deim/deim_utils.py | RMSNorm、SwiGLUFFN、Gate、MLP |

### 23.2 训练与 Loss

| 文件 | 主要内容 |
|---|---|
| engine/deim/denoising.py | Denoising Query 构造 |
| engine/deim/matcher.py | Hungarian Matching 与后期匹配成本 |
| engine/deim/deim_criterion.py | MAL、BBox、FGL、DDF 和辅助损失 |
| engine/solver/det_solver.py | 训练 Solver |
| engine/solver/det_engine.py | 训练与验证循环 |
| engine/data/dataloader.py | Batch、MixUp、Copy-Blend 等数据处理 |

### 23.3 配置文件

| 文件 | 用途 |
|---|---|
| configs/base/deimv2.yml | 模型默认参数、Decoder、Query、Loss、增强等 |
| configs/deimv2/deimv2_dinov3_x_coco.yml | DEIMv2-X（本文主线） |
| configs/deimv2/deimv2_dinov3_l_coco.yml | DEIMv2-L |
| configs/deimv2/deimv2_dinov3_s_coco.yml | DEIMv2-S |
| configs/deimv2/deimv2_dinov3_m_coco.yml | DEIMv2-M |
| configs/deimv2/deimv2_hgnetv2_n_coco.yml | Nano |
| configs/deimv2/deimv2_hgnetv2_pico_coco.yml | Pico |

### 23.4 论文与源码之间的重要差异

#### 差异一：L 模型隐藏维度

论文 Table 1 中 L 的 Encoder / Decoder Dimension 标为 256。

但本文核对的官方 GitHub L YAML 和官方发布模型配置使用：

$$
hidden\_dim=224
$$

这一差异只针对 L 配置。本文主线采用 X，其 hidden_dim=256；不要把 L 的 224 维配置套用到 X。

#### 差异二：S 模型 interaction_indexes

当前 GitHub 主线配置中的 S 模型为：

~~~yaml
interaction_indexes: [3, 7, 11]
~~~

作者 Hugging Face 发布的 S 模型 config.json 中则显示：

~~~json
"interaction_indexes": [5, 8, 11]
~~~

这说明训练配置和发布权重配置存在版本差异。复现时应使用与目标权重匹配的配置，不能随意把两者混合。

#### 差异三：FLOPs 统计

官方仓库 2026-10-22 明确修正了 FLOPs 统计逻辑，因为此前的工具遗漏 Attention FLOPs。

因此，旧论文表格与当前 README 的 GFLOPs 可能不同。另外，论文引言中曾出现 DEIMv2-X 为 57.6 AP 的表述，而 Table 3 和结论报告 57.8 AP；本文以论文 Table 3 和官方 Model Zoo 的 57.8 为准。

#### 差异四：Copy-Blend 的对象区域

论文使用“添加不带背景的新对象”的描述，但当前源码主要依据 Bounding Box 裁剪矩形区域。它不等于实例 Mask 级别的精确抠图。

### 23.5 预训练 Backbone 与检测权重不是一回事

DEIMv2 训练需要区分：

**预训练 Backbone 权重：**

- L：DINOv3 ViT-Small。
- X：DINOv3 ViT-Small+。
- S：作者蒸馏的 ViT-Tiny。
- M：作者蒸馏的 ViT-Tiny+。

**检测器完整权重：**

包含：

- Backbone。
- STA 或 LiteEncoder。
- HybridEncoder。
- Decoder。
- 分类与框回归 Head。

如果只是下载 DINOv3 Backbone 权重，并不意味着已经拥有训练好的 DEIMv2 检测器。

### 23.6 Hugging Face 官方模型

作者发布的模型位于：

[https://huggingface.co/Intellindust](https://huggingface.co/Intellindust)

README 中提供了 S/M/L/X 和 HGNetv2 轻量模型的下载入口。

加载检测器时需要同时匹配模型配置和权重，不能只把一个 DINOv3 预训练权重当作完整检测模型加载。

---

## 24. 训练、推理与部署

### 24.1 环境准备

官方 README 推荐：

~~~bash
conda create -n deimv2 python=3.11 -y
conda activate deimv2
pip install -r requirements.txt
~~~

README 提到作者测试过 PyTorch 2.5.1 和 2.4.1，并建议 PyTorch 2.0 或更高版本。

具体依赖版本应以仓库当前 requirements.txt 为准。

### 24.2 预训练 Backbone 准备

HGNetv2 模型会在训练时自动下载 Backbone 权重。

DINOv3 路线需要提前准备 Backbone：

- L：DINOv3 ViT-Small。
- X：DINOv3 ViT-Small+。
- S：作者提供的 ViT-Tiny 蒸馏权重。
- M：作者提供的 ViT-Tiny+ 蒸馏权重。

按官方说明放入 ckpts 目录。

### 24.3 自定义数据集

官方支持 COCO 格式数据集。

需要准备：

~~~text
dataset/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── instances_train.json
    └── instances_val.json
~~~

自定义数据集时需要修改：

- num_classes。
- remap_mscoco_category=False。
- train_dataloader 的图片目录和标注路径。
- val_dataloader 的图片目录和标注路径。

类别 ID 和 COCO 类别映射要保持一致。

### 24.4 训练命令

以 DEIMv2-X 为例：

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --master_port=7777 --nproc_per_node=4 \
train.py \
-c configs/deimv2/deimv2_dinov3_x_coco.yml \
--use-amp \
--seed=0
~~~

### 24.5 测试命令

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --master_port=7777 --nproc_per_node=4 \
train.py \
-c configs/deimv2/deimv2_dinov3_x_coco.yml \
--test-only \
-r model.pth
~~~

### 24.6 微调命令

~~~bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --master_port=7777 --nproc_per_node=4 \
train.py \
-c configs/deimv2/deimv2_dinov3_x_coco.yml \
--use-amp \
--seed=0 \
-t model.pth
~~~

### 24.7 ONNX / TensorRT 部署注意事项

官方导出流程：

~~~bash
pip install onnx onnxsim
python tools/deployment/export_onnx.py --check \\
  -c configs/deimv2/deimv2_dinov3_x_coco.yml \\
  -r model.pth
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
~~~

部署时需要检查：

1. 输入图片的尺寸与训练配置一致。
2. 输出的类别数和 Query 数量。
3. PostProcessor 是否已经合并到导出图中。
4. 是否需要在模型外部完成坐标还原。
5. FP16 下 Deformable Attention 的数值稳定性。
6. TensorRT 对 Grid Sample、动态 Shape 和相关算子的支持情况。

官方 README 特别提醒：

**FP16 推理建议使用 TensorRT 10.6 或更高版本，以保证稳定执行和正确检测结果。** TensorRT 10.4 的 FP16 推理存在可能输出错误的已知问题；旧版本应使用 FP32，或对导出 Engine 和端到端结果进行严格验证。

不要只根据 ONNX 能够导出就认为 TensorRT 部署已经验证通过。还需要对照 PyTorch、ONNX Runtime 和 TensorRT 的输出进行数值与检测结果检查。

### 24.8 许可证与商业使用

DEIMv2 当前仓库使用作者自定义的 DEIMv2 License。

该许可证允许学术研究、教育、个人实验和其他非商业用途；商业部署、商业产品集成、付费推理服务等需要向作者申请单独的商业许可。

因此，在用于商业产品或实际生产环境之前，必须先确认：

- DEIMv2 源码和权重的授权。
- DINOv3 第三方权重的授权。
- 其他第三方依赖和模型的授权。

不能把 GitHub 可以免费下载等同于允许商业使用。

---

## 25. 总结：理解 DEIMv2 最重要的是什么？

如果只记住 DEIMv2 的核心数据流，可以记住下面这句话：

**DINOv3 或 HGNetv2 从图片中提取特征；STA 或 LiteEncoder 将特征适配为检测所需的多尺度表示；HybridEncoder 进行尺度内交互和跨尺度融合；Encoder 对空间位置生成候选预测并选出 Top-K Query；Decoder 通过 Self-Attention 和 Multi-Scale Deformable Cross-Attention 逐层细化 Query；最后使用分类 Head 和分布式 Bounding Box Head 输出检测结果。训练阶段则通过 Hungarian Matching、Denoising Query、MAL、FGL、DDF 和 Dense O2O 提供监督。**

最重要的几个理解点：

1. DEIMv2-X 使用的是 DINOv3 ViT-Small+，而不是 DINOv3 ViT-L。
2. STA 不只是对 ViT 特征进行上采样，还包含从原图提取局部细节的 CNN 分支。
3. HybridEncoder 中的 FPN + PAN 在当前 DEIM 配置下使用 Sum 融合，不是 YOLO 常见的 Concat。
4. Decoder 的 Query 默认来自 Encoder Top-K，而不是原始 DETR 的可学习 Query Content。
5. Denoising Query 数量根据 Batch 中 GT 数量动态变化，num_denoising=100 不等于实际固定 100 个。
6. Decoder 使用分布式回归，132 个 Logits 表示四条边各自 33 个离散区间。
7. Hungarian Matching 不参与反向传播；它只确定预测与 GT 的对应关系。
8. DINOv3 带来的收益主要体现在中、大目标，小目标提升并不明显。
9. 对极小、密集目标，输入分辨率、Query 数量、特征步长和标签质量仍然是关键因素。

理解这些内容后，再阅读 DEIMv2 的官方源码，就可以把论文中的模块名称和实际执行的数据流对应起来。

---

## 参考资料

### 论文

1. Huang et al., [Real-Time Object Detection Meets DINOv3，arXiv 2025/2026](https://arxiv.org/abs/2509.20787v5)。
2. Huang et al., [DEIM: DETR with Improved Matching for Fast Convergence，CVPR 2025](https://arxiv.org/abs/2412.04234)。
3. Peng et al., [D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement，ICLR 2025](https://arxiv.org/abs/2410.13842)。
4. Oquab et al., [DINOv3](https://arxiv.org/abs/2508.10104)。
5. Lv et al., [RT-DETRv2: Improved Baseline with Bag-of-Freebies for Real-Time Detection Transformer](https://arxiv.org/abs/2407.17140)。
6. Zhu et al., [Deformable DETR: Deformable Transformers for End-to-End Object Detection](https://arxiv.org/abs/2010.04159)。
7. Dosovitskiy et al., [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)。
8. Cui et al., [Beyond Self-Supervision: A Simple Yet Effective Network Distillation Alternative to Improve Backbones（HGNetv2）](https://arxiv.org/abs/2103.17239)。

### 官方代码与模型

9. [DEIMv2 官方 GitHub 仓库](https://github.com/Intellindust-AI-Lab/DEIMv2)。
10. [本文核对的 DEIMv2 源码提交](https://github.com/Intellindust-AI-Lab/DEIMv2/tree/f005f50ce565e63f6c298feccb51901a98c3d035)。
11. [DEIMv2 官方 Hugging Face 组织](https://huggingface.co/Intellindust)。
12. [DINOv3 官方 GitHub](https://github.com/facebookresearch/dinov3)。
13. [DINOv3 官方模型页面](https://ai.meta.com/dinov3/)。
14. [DEIMv2 官方项目页面](https://intellindust-ai-lab.github.io/projects/DEIMv2/)。
15. [DEIMv2 License](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/LICENSE.md)。

### 关键源码

16. [dinov3_adapter.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/backbone/dinov3_adapter.py)：DINOv3STAs 和 SpatialPriorModulev2。
17. [hybrid_encoder.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/hybrid_encoder.py)：HybridEncoder、FPN、PAN 和 RepNCSPELAN。
18. [lite_encoder.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/lite_encoder.py)：LiteEncoder 和 GAP_Fusion。
19. [deim_decoder.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_decoder.py)：DEIMTransformer、Anchor Generation、Top-K Query Selection、DN Embedding 和实际 Decoder Layer。
20. [dfine_decoder.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/dfine_decoder.py)：DEIMv2 复用的 Multi-Scale Deformable Attention、Integral 和 LQE。
21. [deim_utils.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_utils.py)：RMSNorm、SwiGLUFFN、Gate 和 MLP。
22. [deim_criterion.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/deim_criterion.py)：MAL、BBox、FGL、DDF 和辅助损失。
23. [matcher.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/matcher.py)：Hungarian Matching 与后期匹配成本切换。
24. [denoising.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/denoising.py)：Denoising Query 构造、Label Noise、Box Noise 和 Attention Mask。
25. [postprocessor.py](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/deim/postprocessor.py)：Sigmoid、Top-K 和 Bounding Box 坐标还原。
26. [DEIMv2-X 配置](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/configs/deimv2/deimv2_dinov3_x_coco.yml)。
27. [DEIMv2 基础配置](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/configs/base/deimv2.yml)。
28. [yaml_config.py：优化器如何收集所有 requires_grad 参数](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/engine/core/yaml_config.py)。
