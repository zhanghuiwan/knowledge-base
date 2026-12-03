---
title: "DETR：从 ResNet-50 到 Object Query 的完整架构与维度解析"
description: "以原始 DETR-R50 为例，逐层拆解输入预处理、ResNet-50、特征投影、位置编码、Transformer Encoder/Decoder、Object Query、Hungarian Matching 与检测框输出。"
---

# DETR：从 ResNet-50 到 Object Query 的完整架构与维度解析

## 阅读说明

本文介绍的是 **2020 年原始 DETR 的标准目标检测版本**，主要以官方代码中的 DETR-R50（ResNet-50 Backbone）为例。重点不是简单介绍 Transformer，而是沿着一张图片进入网络之后的真实数据流，逐层追踪 Tensor Shape，解释模型如何从图像特征得到实例级 Query，最后预测类别和 Bounding Box。

为了让尺寸变化可以直接计算，全文使用下面这组示例：

- 输入图片经过验证集预处理后为 $800\times1280$。
- Batch Size 记为 $B$；讲解单张图片时可以令 $B=1$。
- CNN 特征统一使用 $[B,C,H,W]$。
- Transformer 序列为了阅读方便，优先使用 $[B,N,D]$；但原始 DETR 的 PyTorch 源码实际使用 sequence-first，即 $[N,B,D]$。
- $N$ 表示 Token 数量，$D$ 表示每个 Token 的特征维度。

本文会区分三类信息：

1. **论文设计**：原始论文提出的任务定义、整体架构和训练思想。
2. **官方实现**：Facebook Research DETR 仓库中的实际模块、默认参数和前向传播。
3. **维度示例**：在 $800\times1280$ 输入条件下，根据官方实现推导出的 Tensor Shape。

原始转载文章仍保留在 [DETR 原文转载](/articles/detr/)；本文是独立的技术讲解，不替代原文。

---

## 1. DETR 想解决什么问题？

### 1.1 传统目标检测为什么需要 Anchor、Proposal 和 NMS？

在 DETR 出现之前，主流检测器通常先产生大量候选位置，再从候选位置中筛选最终目标。

典型流程包括：

- **Two-stage 检测器**：例如 Faster R-CNN，先产生 Region Proposal，再对 Proposal 分类和回归。
- **Anchor-based One-stage 检测器**：例如早期 YOLO、RetinaNet，在特征图不同位置放置 Anchor，再预测类别和边界框偏移。
- **部分 Anchor-free 检测器**：例如 FCOS、CenterNet，虽然不依赖传统 Anchor，但仍会在多个空间位置产生密集预测。

这些方法通常会在同一个真实目标周围产生多个高度重叠的候选框，因此推理阶段需要 NMS（Non-Maximum Suppression，非极大值抑制）删除冗余框。

NMS 并不是检测任务本身的必然组成部分，而是传统密集候选预测范式下常见的后处理方式。

### 1.2 DETR 的核心思想：把检测看成集合预测

DETR 改变了预测方式：

> 不再让模型在大量候选框中寻找正确结果，而是让模型直接预测一个固定大小的目标集合，并通过一对一匹配训练这些预测。

设一张图片中真实目标集合为：

$$
Y=\{(c_i,b_i)\}_{i=1}^{N}
$$

其中：

- $N$：图片中真实目标数量。
- $c_i$：第 $i$ 个目标的类别。
- $b_i=(c_x,c_y,w,h)$：归一化 Bounding Box。

DETR 使用固定数量的 $Q$ 个 Object Queries，直接输出：

$$
\hat{Y}=\{(\hat{c}_i,\hat{b}_i)\}_{i=1}^{Q}
$$

原始 DETR-R50 默认 $Q=100$。

训练时通过 Hungarian Matching（匈牙利匹配）将预测集合与真实集合进行一对一匹配；没有匹配到真实目标的 Query 被监督为 **no-object**。因此模型能够学习输出不重复的目标集合，而不依赖传统 NMS。

### 1.3 DETR 的两个关键组成

| 关键设计 | 解决的问题 |
|---|---|
| Transformer Encoder-Decoder | 建模图像全局上下文，并让目标 Query 从图像特征中提取信息 |
| Set-based Global Loss + Hungarian Matching | 建立预测与真实目标的一对一关系，减少重复预测 |

需要注意，**DETR 的核心创新不只是“把 Transformer 用在检测上”**。真正重要的是：固定数量的 Object Queries、集合预测、二分图匹配损失三者共同构成了一个端到端检测框架。

“端到端、无需 NMS”也不意味着推理阶段完全没有任何处理。模型仍然需要将归一化坐标转换回原图坐标，并且实际应用通常会根据置信度阈值筛选结果；只是模型本身不再依赖传统 NMS 来合并重复框。

---

## 2. 原始 DETR-R50 整体架构

### 2.1 整体数据流

![DETR-R50 整体网络结构与 Tensor Shape](./assets/detr-overview.svg)

原始 DETR-R50 的检测路径可以拆成四个主要部分：

1. **Backbone：ResNet-50**，把输入图像编码为高层二维特征图。
2. **Feature Projection + Transformer Encoder**，将二维特征图变成 Token 序列，并进行全局特征交互。
3. **Object Queries + Transformer Decoder**，让固定数量的 Query 从图像 Memory 中读取信息，形成实例级特征。
4. **Prediction Heads**，对每个 Query 分别预测类别和 Bounding Box。

标准目标检测版 DETR 不包含 FPN 或 PAN，也不使用多尺度特征融合。它只把 ResNet-50 最后一个 Stage 的特征送入 Transformer。

### 2.2 DETR-R50 的主要配置

以下是原始 DETR 代码中常见的 R50 配置：

| 参数 | 配置 | 含义 |
|---|---:|---|
| Backbone | ResNet-50 | 卷积特征提取网络 |
| Backbone Output Channels | 2048 | 最后一个 Stage 的通道数 |
| Backbone Output Stride | 32 | 标准 R50 检测版本 |
| Hidden Dimension | 256 | Transformer Token 维度 |
| Encoder Layers | 6 | Encoder 层数 |
| Decoder Layers | 6 | Decoder 层数 |
| Attention Heads | 8 | 多头注意力头数 |
| Head Dimension | 32 | 每个 Head 的维度，$256/8$ |
| FFN Dimension | 2048 | Transformer 前馈网络中间维度 |
| Object Queries | 100 | 每张图像的检测槽位数量 |
| Dropout | 0.1 | Transformer 中的 Dropout |
| Position Embedding | Sine | 默认二维正弦位置编码 |
| 参数量 | 约 41.3M | 论文中的 DETR-R50 检测模型规模 |

参数量是论文报告的模型规格，不等同于权重文件大小；实际统计也可能因实现版本、是否包含分割头等因素而变化。

### 2.3 标准检测版与分割版不要混淆

标准检测版只返回 ResNet 的 Layer4 特征。

官方代码在启用分割任务时，会让 Backbone 同时返回 Layer1～Layer4 的中间特征，并额外增加 Mask Head。那是 DETR 的分割扩展，不应把它的多层特征路径误认为标准检测版自带 FPN。

本文后续的主线始终是**标准 DETR-R50 目标检测版**。

---

## 3. 输入图片与预处理

### 3.1 DETR 不强制将图片 Resize 成正方形

原始 DETR 保持图像宽高比，按照短边目标尺寸缩放，并限制长边最大尺寸。

官方 COCO 验证流程使用：

- 短边目标尺寸：800。
- 长边最大尺寸：1333。

训练时使用多尺度 Resize，短边尺寸从以下列表随机选择：

$$
[480,512,544,576,608,640,672,704,736,768,800]
$$

训练增强还包含随机水平翻转，以及另一条随机 Resize、Random Crop、再次 Resize 的增强路径。

例如，原图为：

$$
1600\times2560
$$

短边从 1600 缩放到 800，缩放比例为 $0.5$，得到：

$$
800\times1280
$$

转换为 PyTorch 的 NCHW 格式：

$$
X\in\mathbb{R}^{B\times3\times800\times1280}
$$

随后执行 ToTensor 和 Normalize。官方 COCO 实现使用 ImageNet 均值和标准差：

$$
\mu=[0.485,0.456,0.406]
$$

$$
\sigma=[0.229,0.224,0.225]
$$

### 3.2 不同尺寸图片如何组成 Batch？

因为 DETR 保留宽高比，同一个 Batch 中的图片可能有不同的高和宽。

官方实现使用 **NestedTensor** 将图片填充到当前 Batch 的最大尺寸，并同时保存一个 Padding Mask：

- **tensors**：填充后的图像 Tensor，形状为 $[B,3,H_{\max},W_{\max}]$。
- **mask**：形状为 $[B,H_{\max},W_{\max}]$ 的布尔 Tensor。
- **mask=False**：真实图像区域。
- **mask=True**：Padding 区域。

例如：

| 图片 | Resize 后尺寸 |
|---|---|
| Image A | $800\times1280$ |
| Image B | $640\times960$ |

组成 Batch 后，图片 Tensor 会填充为：

$$
[B,3,800,1280]
$$

第二张图片右侧和下侧的填充区域由 Mask 标记。这个 Mask 会继续传入 Transformer，避免 Padding 位置作为有效 Key 参与注意力计算。

本文使用的 $800\times1280$ 恰好可以被 32 整除，因此后续 ResNet 特征图尺寸比较直观。实际任意尺寸输入时，卷积输出尺寸需要按照卷积的步长、填充和取整规则计算。

---

## 4. Backbone：ResNet-50 提取图像特征

### 4.1 为什么选择 ResNet-50？

原始 DETR 使用 ImageNet 预训练的 ResNet 作为 CNN Backbone。ResNet 负责提取图像中的边缘、纹理、局部结构和高层语义特征。

Transformer 并不直接接收原始 RGB 图片，而是接收 CNN 提取后的特征图。

标准 DETR-R50 的 Backbone 输出通道数为 2048，输出步长为 32。

### 4.2 ResNet-50 各 Stage 的尺寸变化

![ResNet-50 Backbone 各层特征尺寸变化](./assets/detr-resnet50.svg)

输入：

$$
X\in\mathbb{R}^{B\times3\times800\times1280}
$$

各层尺寸变化如下：

| 网络层 | 结构 | 输出通道 | 输出空间尺寸 | 相对输入步长 |
|---|---|---:|---:|---:|
| Input | RGB Image | 3 | $800\times1280$ | 1 |
| Conv1 | $7\times7$, stride 2 | 64 | $400\times640$ | 2 |
| MaxPool | $3\times3$, stride 2 | 64 | $200\times320$ | 4 |
| Layer1 / C2 | 3 个 Bottleneck | 256 | $200\times320$ | 4 |
| Layer2 / C3 | 4 个 Bottleneck | 512 | $100\times160$ | 8 |
| Layer3 / C4 | 6 个 Bottleneck | 1024 | $50\times80$ | 16 |
| Layer4 / C5 | 3 个 Bottleneck | 2048 | $25\times40$ | 32 |

标准 DETR 检测版只取 Layer4：

$$
F\in\mathbb{R}^{B\times2048\times25\times40}
$$

因此，空间位置数量为：

$$
N=25\times40=1000
$$

这里要特别注意：**标准 DETR 并不会把 C2、C3、C4、C5 四个尺度全部送进 Transformer。** 其他 Stage 的特征在标准检测路径中不会直接进入检测头。

### 4.3 Bottleneck 内部如何改变通道数？

以一个不改变空间尺寸的 ResNet Bottleneck 为例：

1. 第一个 $1\times1$ Conv：将通道数从 2048 压缩到 512。
2. 第二个 $3\times3$ Conv：在 512 通道上提取空间特征。
3. 第三个 $1\times1$ Conv：将通道数从 512 扩展回 2048。
4. 主分支与 Shortcut 残差分支相加，再经过 ReLU。

可以表示为：

~~~text
Input [B, 2048, H, W]
       │
       ├─────────────────────────────┐
       │                             │
    Conv 1×1                         │
    2048 → 512                       │
       │                             │
    Conv 3×3                         │
    512 → 512                        │
       │                             │
    Conv 1×1                         │
    512 → 2048                       │
       │                             │
       └──────── Residual Add ────────┘
                     │
                    ReLU
                     │
Output [B, 2048, H, W]
~~~

Layer4 的第一个 Bottleneck 还要完成下采样，因此 Shortcut 分支也需要投影以匹配形状。

### 4.4 Backbone 的训练细节

官方实现使用 FrozenBatchNorm2d。默认 lr_backbone 大于 0 时，Backbone 并不是完全冻结：源码会冻结 Stem 和 Layer1，只让 Layer2、Layer3、Layer4 中的参数参与训练；如果将 Backbone 学习率设为 0，则整个 Backbone 冻结。

这属于官方训练代码的参数更新策略，不是 DETR 架构本身的必要限制。

---

## 5. Feature Projection：2048 通道映射到 256 维

ResNet-50 输出：

$$
F\in\mathbb{R}^{B\times2048\times25\times40}
$$

Transformer 的隐藏维度设置为 256，因此需要先使用一个 $1\times1$ 卷积将通道数从 2048 映射到 256。

~~~python
self.input_proj = nn.Conv2d(
    2048,
    256,
    kernel_size=1
)
~~~

输出：

$$
Z\in\mathbb{R}^{B\times256\times25\times40}
$$

这个操作只改变 Channel，不改变空间分辨率。

对于每一个空间位置 $(i,j)$，都可以将它看作一次 2048 维到 256 维的线性映射：

$$
z_{i,j}=W x_{i,j}+b
$$

其中：

- $x_{i,j}\in\mathbb{R}^{2048}$。
- $W\in\mathbb{R}^{256\times2048}$。
- $b\in\mathbb{R}^{256}$。
- $z_{i,j}\in\mathbb{R}^{256}$。

该卷积的参数量为：

$$
2048\times256+256=524544
$$

约为 0.525M。

---

## 6. Flatten：将二维特征图变成 Token 序列

经过 Projection 后：

$$
Z\in\mathbb{R}^{B\times256\times25\times40}
$$

Transformer 处理的是 Token 序列，因此需要把二维空间展平。

首先将高和宽合并：

$$
[B,256,25,40]\rightarrow[B,256,1000]
$$

再交换维度：

$$
[B,256,1000]\rightarrow[B,1000,256]
$$

所以 Transformer 接收到的图像特征为：

$$
X_{\text{tokens}}\in\mathbb{R}^{B\times1000\times256}
$$

原始源码中的写法是：

~~~python
src = src.flatten(2).permute(2, 0, 1)
~~~

因此，源码实际使用：

$$
[1000,B,256]
$$

这与本文采用的 $[B,1000,256]$ 只是维度排列顺序不同，不代表模型计算发生变化。

### 6.1 一个 Token 代表原图中的什么？

这里的 Token 不是直接把原图切成一个个 $32\times32$ 的小块，再将每个小块独立编码。

每个 Token 来自 ResNet 最后一个特征图中的一个空间位置。它已经经过多层卷积和残差结构的计算，具有较大的感受野，包含周围区域的信息。

因此，DETR 的图像 Token 是 CNN 编码后的空间特征，而不是原始 RGB Patch。

---

## 7. Position Encoding：为什么还需要位置编码？

Flatten 之后，Transformer 接收到 1000 个 256 维 Token。

但是，Transformer 的 Self-Attention 本身并不知道每个 Token 原本位于图像的什么位置。为了保留二维空间布局，DETR 为每个 Token 添加二维位置编码。

### 7.1 二维 Sine Position Embedding

原始 DETR 默认使用 Sine 位置编码。

对于每个空间位置 $(x,y)$：

$$
PE(x,y)=Concat(PE_y(y),PE_x(x))
$$

Hidden Dimension 为 256，因此：

- X 方向编码维度：128。
- Y 方向编码维度：128。
- 拼接后总维度：256。

$$
PE(x,y)\in\mathbb{R}^{256}
$$

位置编码使用不同频率的 Sin/Cos 函数构造。官方实现还会根据有效区域的 Mask 计算坐标，并将坐标归一化到 $[0,2\pi]$ 的范围。

对于 $25\times40$ 的特征图：

$$
P\in\mathbb{R}^{B\times256\times25\times40}
$$

Flatten 后：

$$
P\in\mathbb{R}^{B\times1000\times256}
$$

### 7.2 位置编码如何参与 Attention？

一个容易忽略的实现细节是：原始 DETR 并不是简单地在输入处执行一次 $X'=X+P$，然后把 $X'$ 送入所有层。

在官方 Transformer 的 Post-Norm 实现中，Encoder Self-Attention 的计算方式是：

$$
Q=(X+P)W_Q
$$

$$
K=(X+P)W_K
$$

$$
V=XW_V
$$

也就是说：

- Query 和 Key 使用加入位置编码后的特征。
- Value 使用原始视觉特征，不直接加位置编码。

Decoder 中也遵循类似规则：Object Query 的位置嵌入参与 Query/Key 的计算，图像位置编码参与 Cross-Attention 的 Key 计算，而 Value 来自对应的内容特征。

位置编码的作用是让 Attention 计算能够区分空间位置，而不是把位置编码当成另一张图像特征图进行拼接。

---

## 8. Transformer Encoder：1000 个图像 Token 进行全局交互

现在 Encoder 有两个主要输入：

$$
X\in\mathbb{R}^{B\times1000\times256}
$$

$$
P\in\mathbb{R}^{B\times1000\times256}
$$

原始 DETR 使用 6 层结构相同、参数独立的 Transformer Encoder Layer。

每一层包含：

1. Multi-Head Self-Attention。
2. Residual Connection + LayerNorm。
3. Feed Forward Network（FFN）。
4. Residual Connection + LayerNorm。

标准配置使用 Post-Norm，即先执行子层计算，再进行残差相加和 LayerNorm。

### 8.1 Encoder 的 Q、K、V 从哪里来？

输入：

$$
X\in\mathbb{R}^{B\times1000\times256}
$$

概念上使用三个线性投影得到：

$$
Q=X_pW_Q,\quad K=X_pW_K,\quad V=XW_V
$$

其中：

$$
X_p=X+P
$$

三个投影的输出维度均为：

$$
Q,K,V\in\mathbb{R}^{B\times1000\times256}
$$

原始实现使用 PyTorch nn.MultiheadAttention，Q/K/V 投影在模块内部完成。这里拆开写是为了说明数学过程。

### 8.2 Multi-Head Attention 的维度变化

DETR 使用 8 个 Attention Heads：

$$
HeadDim=\frac{256}{8}=32
$$

因此 Q、K、V 拆分为：

$$
Q,K,V\in\mathbb{R}^{B\times8\times1000\times32}
$$

对于一个 Head：

$$
Q_h\in\mathbb{R}^{1000\times32}
$$

$$
K_h^T\in\mathbb{R}^{32\times1000}
$$

相乘得到 Attention Score：

$$
A_h=\frac{Q_hK_h^T}{\sqrt{32}}
$$

$$
A_h\in\mathbb{R}^{1000\times1000}
$$

经过 Softmax 后，再与 Value 相乘：

$$
O_h=Softmax(A_h)V_h
$$

矩阵维度：

$$
[1000,1000]\times[1000,32]=[1000,32]
$$

8 个 Head 的结果拼接：

$$
[B,8,1000,32]\rightarrow[B,1000,256]
$$

再经过 Output Projection，最终输出仍然是：

$$
O\in\mathbb{R}^{B\times1000\times256}
$$

### 8.3 Encoder Attention 的空间含义

Encoder 中的 Self-Attention 是 1000 个图像 Token 之间的全局交互。

对于每一个 Token，它都可以与其他 999 个位置建立关系。比如某个 Token 位于植物叶片上，它可以聚合其他叶片、茎部、背景以及图像其他位置的信息。

这使得 Encoder 输出的特征不再只是局部 CNN 特征，而是包含了全局上下文关系的特征。

这里可以和 DINOv3 的 Patch Similarity 做一个区分：

| 比较 | DETR Self-Attention | DINOv3 Patch Similarity |
|---|---|---|
| 计算对象 | 学习投影后的 Query 和 Key | 网络输出的 Patch 特征 |
| 计算方式 | 点积、缩放、Softmax | 常用余弦相似度 |
| 数值含义 | 当前 Token 从其他位置聚合信息的权重 | 两个 Patch 的特征相似程度 |
| 是否是同一个概念 | 否 | 否 |

Attention 权重高，不代表两个位置的输出特征余弦相似度一定高；特征相似度高，也不代表它们在当前 Attention 中一定具有高权重。

### 8.4 FFN：对每个 Token 的通道特征进行变换

Attention 负责 Token 之间的信息交互，FFN 负责对每个 Token 的通道特征进行非线性变换。

官方配置：

$$
256\rightarrow2048\rightarrow256
$$

具体过程：

$$
[B,1000,256]
$$

$$
\downarrow Linear
$$

$$
[B,1000,2048]
$$

经过 ReLU 和 Dropout 后，再经过第二个 Linear：

$$
[B,1000,256]
$$

最后执行残差连接和 LayerNorm。

FFN 不改变 Token 数量，也不改变最终 Hidden Dimension。

### 8.5 Encoder 最终输出

6 层 Encoder 的输入和输出维度保持一致：

$$
[B,1000,256]
\xrightarrow{Encoder\times6}
[B,1000,256]
$$

最终结果称为 Encoder Memory：

$$
Memory\in\mathbb{R}^{B\times1000\times256}
$$

到这里，模型仍然没有预测任何 Bounding Box。Encoder 的任务是把图像特征编码成具有全局上下文信息的 Memory。

---

## 9. Object Queries：DETR 最重要的设计之一

### 9.1 Object Query 是什么？

原始 DETR 默认设置 100 个 Object Queries：

~~~python
self.query_embed = nn.Embedding(
    num_queries=100,
    embedding_dim=256
)
~~~

因此，模型中有一个可训练的参数矩阵：

$$
E\in\mathbb{R}^{100\times256}
$$

这 100 个向量在所有图片之间共享。无论输入哪一张图片，模型使用的都是同一套 Query Embeddings。

但它们最终预测什么目标，取决于当前图片的 Encoder Memory 以及 Decoder 中的交互计算。

Object Query 可以理解为 100 个可学习的检测槽位（Detection Slots）。

它不是：

- 一个预先指定的像素点。
- 一个传统 Anchor Box。
- 一个固定的类别向量。
- 从当前图像中通过 Top-K 选出来的高置信度特征。

它的作用是为 Decoder 提供 100 个可学习的查询身份，使模型可以并行地产生 100 个目标预测。

### 9.2 一个关键细节：Decoder 的初始内容是全零

官方源码中，Query Embedding 和 Decoder 的初始内容是两个不同的 Tensor：

~~~python
query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
tgt = torch.zeros_like(query_embed)
~~~

转换成本文使用的 batch-first 表示：

| Tensor | Shape | 初始化方式 | 作用 |
|---|---|---|---|
| query_pos | $[B,100,256]$ | 可学习的 Embedding | 表示每个 Query 的身份/位置嵌入 |
| tgt | $[B,100,256]$ | 全零 | Decoder 初始内容特征 |

为什么初始内容是 0？

因为此时 Query 还没有从当前图像中读取视觉信息。它们需要在 Decoder 中通过 Self-Attention 和 Cross-Attention 逐层更新。

因此，不能简单地把 Object Query 理解成“已经包含某个植物特征的向量”。它在初始阶段更接近一个可学习的查询槽位，后续才逐渐形成实例级表示。

---

## 10. Transformer Decoder：从图像 Memory 中提取实例级特征

Encoder 输出：

$$
Memory\in\mathbb{R}^{B\times1000\times256}
$$

Object Queries：

$$
E\in\mathbb{R}^{B\times100\times256}
$$

Decoder 的任务是让 100 个 Query 分别从 1000 个图像 Token 中提取信息，最终形成 100 个实例级特征。

原始 DETR 使用 6 层 Transformer Decoder，每层包含：

1. Query Self-Attention。
2. Query-to-Image Cross-Attention。
3. FFN。

### 10.1 Decoder 第一步：Query Self-Attention

这里的 Self-Attention 不再处理 1000 个图像 Token，而是处理 100 个 Object Queries。

输入：

$$
T\in\mathbb{R}^{B\times100\times256}
$$

Query 和 Key 使用 Query Position Embedding：

$$
Q=(T+E)W_Q
$$

$$
K=(T+E)W_K
$$

Value 使用 Query Content：

$$
V=TW_V
$$

拆分 8 个 Head 后：

$$
Q,K,V\in\mathbb{R}^{B\times8\times100\times32}
$$

Attention Matrix：

$$
A\in\mathbb{R}^{B\times8\times100\times100}
$$

最终输出：

$$
T'\in\mathbb{R}^{B\times100\times256}
$$

这一步让不同 Query 之间交换信息。它可以帮助模型学习不同预测槽位之间的关系，但不能单独保证每个 Query 必然对应不同目标；减少重复预测的关键仍然包括一对一匹配训练。

### 10.2 Decoder 第二步：Cross-Attention

Cross-Attention 才是真正让 Object Query 读取图像特征的步骤。

它的输入来自两个不同的序列：

| 特征 | 来源 | Shape |
|---|---|---|
| Query | Decoder 当前的 100 个 Query | $[B,100,256]$ |
| Key | Encoder Memory + Image Position | $[B,1000,256]$ |
| Value | Encoder Memory | $[B,1000,256]$ |

公式：

$$
Q=(T'+E)W_Q
$$

$$
K=(Memory+P)W_K
$$

$$
V=MemoryW_V
$$

拆分 8 个 Head：

$$
Q\in\mathbb{R}^{B\times8\times100\times32}
$$

$$
K,V\in\mathbb{R}^{B\times8\times1000\times32}
$$

对于一个 Head，计算 Attention Score：

$$
A=\frac{QK^T}{\sqrt{32}}
$$

矩阵维度：

$$
[100,32]\times[32,1000]
$$

因此：

$$
A\in\mathbb{R}^{100\times1000}
$$

每个 Query 都会对全部 1000 个图像 Token 计算注意力权重。经过 Softmax 后，与 Value 相乘：

$$
O=AV
$$

$$
[100,1000]\times[1000,32]=[100,32]
$$

8 个 Head 拼接并经过 Output Projection：

$$
O\in\mathbb{R}^{B\times100\times256}
$$

![Encoder Self-Attention 与 Decoder Cross-Attention 的维度对比](./assets/detr-attention.svg)

**关键理解：DETR 不是从 1000 个图像 Token 中直接挑选 100 个 Token。** 它是让 100 个 Query 分别对整张图像的 1000 个 Token 进行加权聚合，每个 Query 都可能读取多个空间位置的信息。

### 10.3 如何理解不同 Query 的 Cross-Attention？

假设一张图像里有三株植物：

- Query 1 可能逐渐学会聚合第一株植物附近的特征。
- Query 2 可能聚合第二株植物附近的特征。
- Query 3 可能聚合第三株植物附近的特征。
- 其他 Query 最终可能被预测为 no-object。

这只是帮助理解的示意。真实模型中的 Attention 权重可能覆盖多个局部区域，也不等同于物体分割 Mask 或最终 Bounding Box。

不同 Query 的关注区域由训练过程学习，并不是人为规定 Query 1 永远负责左侧、Query 2 永远负责右侧。

### 10.4 Decoder 第三步：FFN

与 Encoder 类似，Decoder 的 FFN 也使用：

$$
256\rightarrow2048\rightarrow256
$$

输入和输出：

$$
[B,100,256]\rightarrow[B,100,2048]\rightarrow[B,100,256]
$$

随后执行残差连接和 LayerNorm。

### 10.5 Decoder 六层输出

每层 Decoder 都会继续更新 100 个 Query 的特征，但维度始终保持：

$$
[B,100,256]
$$

六层 Decoder 的中间输出堆叠后：

$$
hs\in\mathbb{R}^{6\times B\times100\times256}
$$

官方实现会返回各 Decoder 层的中间输出，以支持辅助训练。最终推理结果使用最后一层的输出：

$$
hs_{last}\in\mathbb{R}^{B\times100\times256}
$$

注意：原始 DETR 的 Decoder 并不会把上一层预测的 Bounding Box 当作下一层 Cross-Attention 的空间参考框。它没有后来一些 DETR 变体中的显式 Reference Box Iterative Refinement 机制。

---

## 11. Prediction Heads：256 维 Query 如何变成类别和框？

Decoder 最后一层输出：

$$
H\in\mathbb{R}^{B\times100\times256}
$$

每一个 Query 对应一个 256 维实例级特征。随后分成两个预测分支：

- Classification Head：预测类别。
- Bounding Box Head：预测边界框。

### 11.1 Classification Head

分类头是一个 Linear：

~~~python
self.class_embed = nn.Linear(
    hidden_dim,
    num_classes + 1
)
~~~

对于 COCO，官方代码设置 num_classes=91，因此分类输出维度为：

$$
256\rightarrow92
$$

最终：

$$
pred\_logits\in\mathbb{R}^{B\times100\times92}
$$

其中：

- 前 91 个维度对应类别 ID 空间。
- 最后一个维度表示 no-object。

为什么 COCO 是 92，而不是常见教程中的 81？

官方代码中的 num_classes 实际按照数据集的最大类别 ID 加 1 来设置。COCO 类别 ID 并不是从 0 到 79 完全连续，因此官方实现使用 91，再额外加一个 no-object，最终得到 92 维。

对于自定义数据集，如果类别已经连续编号为 $0,\ldots,K-1$，通常设置 num_classes=K，分类头输出 $K+1$ 维。如果类别 ID 从 1 开始或不连续，则必须根据官方代码的类别 ID 约定设置，不能只把类别数量直接填进去。

### 11.2 Bounding Box Head

边界框回归头是一个三层 MLP：

~~~python
self.bbox_embed = MLP(
    input_dim=256,
    hidden_dim=256,
    output_dim=4,
    num_layers=3
)
~~~

具体结构：

| 层 | 输入 | 输出 | 激活 |
|---|---:|---:|---|
| Linear 1 | 256 | 256 | ReLU |
| Linear 2 | 256 | 256 | ReLU |
| Linear 3 | 256 | 4 | 无 |
| Sigmoid | 4 | 4 | Sigmoid |

最终输出：

$$
pred\_boxes\in\mathbb{R}^{B\times100\times4}
$$

四个数值表示归一化的：

$$
(c_x,c_y,w,h)
$$

其中：

- $c_x$：框中心点 X 坐标。
- $c_y$：框中心点 Y 坐标。
- $w$：框宽度。
- $h$：框高度。

这些数值都经过 Sigmoid，范围在 $[0,1]$。

### 11.3 从归一化坐标还原到像素坐标

假设一张 $1280\times800$ 的图像，某个 Query 输出：

$$
(c_x,c_y,w,h)=(0.5,0.4,0.2,0.3)
$$

换算为像素坐标：

$$
c_x=0.5\times1280=640
$$

$$
c_y=0.4\times800=320
$$

$$
w=0.2\times1280=256
$$

$$
h=0.3\times800=240
$$

再转换成左上角和右下角坐标：

$$
x_1=c_x-\frac{w}{2}=512
$$

$$
y_1=c_y-\frac{h}{2}=200
$$

$$
x_2=c_x+\frac{w}{2}=768
$$

$$
y_2=c_y+\frac{h}{2}=440
$$

最终：

$$
(x_1,y_1,x_2,y_2)=(512,200,768,440)
$$

官方 PostProcess 使用 box_cxcywh_to_xyxy 转换格式，再乘以每张图片对应的宽高，将归一化坐标还原为像素坐标。

### 11.4 推理时到底输出什么？

原始模型的主要输出为：

~~~python
{
    "pred_logits": [B, 100, 92],
    "pred_boxes":  [B, 100, 4]
}
~~~

PostProcess 对分类 logits 做 Softmax，然后在排除最后一个 no-object 类别后，选择最大前景类别及其概率：

~~~python
prob = F.softmax(out_logits, -1)
scores, labels = prob[..., :-1].max(-1)
~~~

因此得到：

| 输出 | Shape | 含义 |
|---|---|---|
| scores | $[B,100]$ | 每个 Query 的最高前景类别概率 |
| labels | $[B,100]$ | 对应的类别 ID |
| boxes | $[B,100,4]$ | 转换后的像素坐标框 |

**官方 PostProcess 不会在这里固定使用 0.7 阈值，也不会执行 NMS。** 它会返回所有 Query 的前景分数、类别和框；实际评估或应用可以再设置置信度阈值。

---

## 12. Hungarian Matching：100 个 Query 如何学习预测不同目标？

到目前为止，我们知道模型会输出 100 个 Query 的预测结果。

假设一张图片中只有 3 个真实目标，模型仍然输出 100 个预测槽位。那么训练时，如何知道哪个 Query 应该对应哪一个真实目标？

DETR 使用 Hungarian Matching（匈牙利匹配）解决这个问题。

![DETR Hungarian Matching 一对一匹配示意图](./assets/detr-hungarian-matching.svg)

### 12.1 构造匹配代价矩阵

假设：

- 预测数量：$Q=100$。
- 真实目标数量：$N=3$。

需要计算每一个预测与每一个真实目标之间的匹配代价：

$$
C\in\mathbb{R}^{100\times3}
$$

对预测 $i$ 和真实目标 $j$，匹配代价由三部分组成：

$$
C_{ij}=
\lambda_{cls}C_{cls}
+\lambda_{bbox}C_{bbox}
+\lambda_{giou}C_{giou}
$$

官方默认匹配权重：

$$
\lambda_{cls}=1,\quad
\lambda_{bbox}=5,\quad
\lambda_{giou}=2
$$

具体为：

**分类代价**

$$
C_{cls}=-p_i(c_j)
$$

其中 $p_i(c_j)$ 是第 $i$ 个预测属于真实类别 $c_j$ 的概率。代码使用负概率作为代价，概率越高，代价越低。

**L1 边界框代价**

$$
C_{bbox}=\|\hat{b}_i-b_j\|_1
$$

比较预测框和真实框的中心点、宽度、高度差异。

**GIoU 代价**

$$
C_{giou}=-GIoU(\hat{b}_i,b_j)
$$

GIoU 越高，负 GIoU 越低，匹配代价越小。

匈牙利算法会寻找总匹配代价最小的一组一对一分配。

### 12.2 未匹配的 Query 怎么处理？

当 100 个 Query 只匹配 3 个真实目标时：

- 3 个 Query 分别匹配 3 个 GT。
- 其余 97 个 Query 没有匹配对象。
- 未匹配 Query 的分类目标被设置为 no-object。

因此，一个真实目标不会同时监督多个 Query 都输出同一个框。

这就是 DETR 不依赖 NMS 的重要原因之一：模型在训练阶段就通过一对一匹配学习集合预测，而不是在推理阶段再对大量重复框进行抑制。

需要注意，Self-Attention 并不是“自动保证 Query 不重复”的唯一机制；真正建立一对一监督关系的是 Hungarian Matching。

### 12.3 DETR 的训练 Loss

匹配完成后，模型计算三类主要损失：

1. 分类交叉熵 Loss。
2. Bounding Box L1 Loss。
3. GIoU Loss。

分类 Loss 会监督全部 Query：

- 匹配到 GT 的 Query 使用对应目标类别。
- 未匹配的 Query 使用 no-object 类别。
- 官方默认 eos_coef=0.1，降低大量 no-object 样本对分类 Loss 的权重。

边界框 Loss 只在匹配成功的预测与 GT 之间计算：

$$
L_{bbox}=\|\hat{b}-b\|_1
$$

$$
L_{giou}=1-GIoU(\hat{b},b)
$$

默认损失权重：

$$
L=L_{cls}+5L_{bbox}+2L_{giou}
$$

实际代码还会按照目标数量进行归一化。cardinality_error 用于记录预测目标数量与真实目标数量的差异，是日志指标，不参与梯度更新。

### 12.4 为什么 Decoder 中间层也会参与训练？

官方实现会返回六层 Decoder 的中间输出，并默认启用辅助解码损失。

最终层用于主要预测，前面五层也会分别计算辅助分类和框回归损失，帮助每一层 Decoder 都学习形成有意义的预测。

推理时，最终检测结果使用最后一层 Decoder 的输出。

---

## 13. DETR 的损失函数：模型究竟怎样判断预测得好不好？

前面已经介绍了 Hungarian Matching 的作用。本节进一步把它和真正参与梯度优化的 Loss 分开，逐项说明 DETR 如何计算分类损失、边界框损失，以及这些损失怎样组合。

为了让过程具体，继续使用一个例子：

- 一张图片中有 3 个真实目标（GT）。
- DETR 有 100 个 Object Queries。
- 每个 Query 输出一个类别分布和一个 Bounding Box。
- COCO 配置下，每个 Query 的分类 logits 有 92 维：91 个类别 ID 空间，加 1 个 no-object。

### 13.1 先区分 Matching Cost 和 Training Loss

这是 DETR 损失计算中最容易混淆的地方。

**Matching Cost 的目的：决定哪个预测框与哪个 GT 配对。**

**Training Loss 的目的：在配对确定之后，计算预测错误，并产生可用于反向传播的梯度。**

两者使用的数学量并不完全相同：

| 项目 | Hungarian Matching Cost | 真正的 Training Loss |
|---|---|---|
| 分类部分 | $-p_i(c_j)$ | 加权 Cross Entropy |
| 框回归部分 | L1 距离 | L1 Loss |
| 框重叠部分 | $-GIoU$ | $1-GIoU$ |
| 是否用于梯度反向传播 | 否 | 是 |
| 作用 | 选择一对一匹配关系 | 更新模型参数 |

对于预测 Query $i$ 和真实目标 $j$，匹配代价为：

$$
C_{ij}=
\lambda_{cls}(-p_i(c_j))
+\lambda_{bbox}\|\hat b_i-b_j\|_1
-\lambda_{giou}GIoU(\hat b_i,b_j)
$$

原始 DETR 默认：

$$
\lambda_{cls}=1,\quad
\lambda_{bbox}=5,\quad
\lambda_{giou}=2
$$

匹配代价权重与真正的 Loss 权重在代码中是两组独立配置：前者由 set_cost_class、set_cost_bbox、set_cost_giou 控制，后者由 bbox_loss_coef、giou_loss_coef 等控制。原始 DETR 默认值恰好相同，但概念和用途不同。

这里的 $p_i(c_j)$ 是预测 Query $i$ 属于 GT 类别 $c_j$ 的 Softmax 概率。

注意：匹配时使用的是负概率，而不是 Cross Entropy。负概率越小，表示该预测对目标类别的置信度越高，越适合匹配。

### 13.2 Hungarian Matching 如何得到匹配结果？

对于 100 个预测和 3 个 GT，先计算一个代价矩阵：

$$
C\in\mathbb{R}^{100\times3}
$$

矩阵中每个元素 $C_{ij}$ 表示第 $i$ 个预测 Query 与第 $j$ 个 GT 的匹配代价。

匈牙利算法寻找总成本最小的一对一分配：

$$
\sigma^*=
\arg\min_{\sigma}
\sum_{j=1}^{N}C_{\sigma(j),j}
$$

其中 $\sigma$ 是将 GT 分配给不同预测 Query 的映射。

假设最后得到：

| GT | 匹配到的 Query | 匹配结果 |
|---|---|---|
| GT 1 | Query 17 | 一对一匹配 |
| GT 2 | Query 42 | 一对一匹配 |
| GT 3 | Query 81 | 一对一匹配 |

这只是一个便于理解的示例，真实匹配由整张代价矩阵共同决定，不是固定 Query 编号。

匹配完成后：

- Query 17、42、81 分别与一个 GT 对应。
- 其他 97 个 Query 没有匹配对象。
- 没有匹配对象的 Query 会被设置为 no-object 分类目标。

**匹配是在每张图片内部独立完成的，不会把 Batch 中不同图片的目标互相匹配。**

另外，官方 HungarianMatcher 的前向计算使用了 no-grad。匹配索引是离散结果，不通过匈牙利算法本身反向传播梯度。

![DETR 分类与框回归损失的监督范围](./assets/detr-loss-decomposition.svg)

### 13.3 分类损失：Cross Entropy

每个 Query 都有一个分类输出。

以 COCO 为例：

$$
z_i\in\mathbb{R}^{92}
$$

经过 Softmax：

$$
p_i(k)=\frac{e^{z_{i,k}}}
{\sum_{r=0}^{91}e^{z_{i,r}}}
$$

对于匹配成功的 Query，分类标签设置为对应 GT 类别；对于未匹配的 Query，分类标签设置为最后一个 no-object 类别。

因此，100 个 Query 都有一个分类监督标签。

假设：

- Query 17 匹配 GT 1，GT 类别为 3。
- Query 42 匹配 GT 2，GT 类别为 5。
- Query 81 匹配 GT 3，GT 类别为 2。
- 其余 Query 全部为 no-object。

那么分类监督大致为：

| Query | 训练目标 |
|---|---|
| Query 17 | 类别 3 |
| Query 42 | 类别 5 |
| Query 81 | 类别 2 |
| Query 0～99 中其余 97 个 | no-object |

分类损失使用加权 Cross Entropy：

$$
L_{cls}=
-\frac{
\sum_{i=1}^{Q}w_{y_i}\log p_i(y_i)
}{
\sum_{i=1}^{Q}w_{y_i}
}
$$

其中：

- $y_i$ 是第 $i$ 个 Query 的监督类别。
- 前景类别权重为 1。
- no-object 类别权重为 $\text{eos\_coef}=0.1$。

为什么 no-object 权重只有 0.1？

因为一张图片通常只有少数真实目标，但 DETR 有固定数量的 Query。若所有未匹配 Query 都按照和前景类别相同的权重计算，数量占多数的 no-object 项可能对分类训练产生过大的影响。

因此，DETR 并没有忽略未匹配 Query，而是降低 no-object 类别的损失权重。

**需要注意：0.1 是类别权重，不是把 97 个未匹配 Query 从 Loss 中删除。**

### 13.4 Bounding Box L1 Loss

分类损失监督所有 100 个 Query，但 Bounding Box Loss 只对匹配成功的 Query 计算。

原始 DETR 的预测框和 GT 框都使用归一化的：

$$
b=(c_x,c_y,w,h)
$$

例如：

$$
\hat b=(0.50,0.40,0.20,0.30)
$$

$$
b=(0.48,0.42,0.18,0.34)
$$

逐项计算绝对误差：

$$
|\hat b-b|=(0.02,0.02,0.02,0.04)
$$

单个目标的 L1 误差为：

$$
L_1=0.02+0.02+0.02+0.04=0.10
$$

对于所有匹配成功的预测，官方实现将四个坐标维度的误差相加，再除以 GT 数量归一化：

$$
L_{bbox}=
\frac{1}{N_b}
\sum_{(i,j)\in\mathcal M}
\|\hat b_i-b_j\|_1
$$

其中：

- $\mathcal M$ 是 Hungarian Matching 得到的匹配集合。
- $N_b$ 是用于归一化的目标数量。

这里除以的是目标数量，而不是目标数量乘以 4。因为源码先对四个坐标的误差求和，再除以目标数。

### 13.5 GIoU Loss

仅仅计算四个坐标的 L1 距离，并不能充分描述两个框的重叠程度。

因此，DETR 还使用 GIoU（Generalized Intersection over Union）。

先将预测框和 GT 框从：

$$
(c_x,c_y,w,h)
$$

转换为：

$$
(x_1,y_1,x_2,y_2)
$$

然后计算：

$$
IoU(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

GIoU 在 IoU 的基础上增加了最小外接矩形的惩罚项：

$$
GIoU(A,B)=IoU(A,B)
-\frac{|C\setminus(A\cup B)|}{|C|}
$$

其中 $C$ 是能够同时包含预测框和真实框的最小外接矩形。

GIoU Loss：

$$
L_{giou}=
\frac{1}{N_b}
\sum_{(i,j)\in\mathcal M}
(1-GIoU(\hat B_i,B_j))
$$

GIoU 越接近 1，Loss 越接近 0。

为什么 L1 和 GIoU 都要使用？

- L1 直接约束中心点、宽度和高度的坐标误差。
- GIoU 从几何重叠角度约束两个框的整体位置关系。

两者提供互补的优化信号。

### 13.6 最终损失函数如何组合？

原始 DETR 检测任务的主损失为：

$$
\boxed{
L=L_{cls}+5L_{bbox}+2L_{giou}
}
$$

各项权重来自官方默认配置：

| Loss | 默认权重 | 作用 |
|---|---:|---|
| Cross Entropy | 1 | 分类 |
| L1 Box Loss | 5 | 坐标回归 |
| GIoU Loss | 2 | 框的几何重叠关系 |

用上面的单目标示例，假设：

- 正确类别概率为 0.8，则该目标的 CE 为 $-\log(0.8)\approx0.223$。
- 四个坐标的 L1 误差之和为 0.10。
- GIoU 为 0.72，则 GIoU Loss 为 0.28。

这一个匹配目标对应的加权贡献可以直观写成：

$$
0.223+5\times0.10+2\times0.28
=1.283
$$

**1.283 只是该匹配目标的示意贡献，不是整张图片的最终 Loss。** 实际分类 Loss 还包括全部未匹配 Query 的 no-object 项，框损失还需要汇总所有匹配目标并按目标数归一化。

另外，官方代码还记录两个容易被误认为训练损失的指标：

- **class_error**：匹配目标上的分类错误率，用于日志观察。
- **cardinality_error**：预测的非 no-object 数量与 GT 数量之间的绝对误差。

cardinality_error 不参与梯度更新；它是监控模型预测数量是否接近真实数量的指标。

### 13.7 为什么六层 Decoder 还会有辅助 Loss？

前面介绍过，DETR 有 6 层 Decoder。官方实现不仅使用最后一层的输出，还会将前五层的输出用于辅助训练。

每层 Decoder 的输出都可以接入相同的分类头和框回归头：

$$
H_1,H_2,\ldots,H_6
$$

对应：

$$
pred\_logits^{(l)},\quad pred\_boxes^{(l)}
$$

最后一层计算主要损失：

$$
L^{(6)}
$$

前五层分别计算辅助损失：

$$
L^{(1)},L^{(2)},\ldots,L^{(5)}
$$

总损失为：

$$
L_{total}=\sum_{l=1}^{6}
\left(
L_{cls}^{(l)}
+5L_{bbox}^{(l)}
+2L_{giou}^{(l)}
\right)
$$

这里每一层的辅助输出也会独立执行 Hungarian Matching，而不是直接复用最后一层的匹配索引。

这样做的目的是让 Decoder 的中间层也能够学习产生有意义的目标预测，改善训练过程。

推理时仍然使用最后一层 Decoder 的输出，不需要把六层的预测结果全部当作最终检测结果。

![六层 Decoder 的辅助损失](./assets/detr-auxiliary-loss.svg)

---

## 14. DETR 的前向传播与反向传播：梯度究竟怎样流动？

现在将前面讲过的网络结构和 Loss 连接起来。

这里需要区分两个方向：

- 前向传播：从输入图片开始，一直到预测结果和 Loss。
- 反向传播：从 Loss 开始，沿着可微分的网络计算图反向计算梯度。

### 14.1 前向传播完整流程

假设输入一张图片，真实标注中有 3 个目标。

**第一步：输入图片和 GT**

图片：

$$
X\in\mathbb R^{3\times800\times1280}
$$

GT：

$$
Y=\{(c_1,b_1),(c_2,b_2),(c_3,b_3)\}
$$

这里 GT 是训练标签，不会作为图像特征输入 Backbone。

**第二步：Backbone 提取特征**

$$
X\rightarrow ResNet50
$$

得到：

$$
F\in\mathbb R^{2048\times25\times40}
$$

**第三步：Projection 和 Transformer Encoder**

$$
F\rightarrow Projection\rightarrow Flatten
$$

得到 1000 个 256 维 Token：

$$
X_{tokens}\in\mathbb R^{1000\times256}
$$

再经过 Encoder，形成：

$$
Memory\in\mathbb R^{1000\times256}
$$

**第四步：Transformer Decoder**

100 个 Object Queries 读取 Encoder Memory：

$$
Memory+Queries\rightarrow Decoder
$$

得到：

$$
H\in\mathbb R^{100\times256}
$$

**第五步：Prediction Heads**

分类头：

$$
pred\_logits\in\mathbb R^{100\times92}
$$

框回归头：

$$
pred\_boxes\in\mathbb R^{100\times4}
$$

**第六步：Hungarian Matching 和 Loss**

将预测结果与 GT 进行匹配，得到：

$$
L=L_{cls}+5L_{bbox}+2L_{giou}
$$

如果开启辅助损失，还要把前五层 Decoder 的辅助损失加到总 Loss 中。

### 14.2 反向传播从哪里开始？

现在已经得到一个标量 Loss：

$$
L_{total}
$$

反向传播要计算每个可训练参数对 Loss 的影响：

$$
\frac{\partial L_{total}}{\partial\theta}
$$

其中 $\theta$ 表示模型中的可训练参数。

例如，分类头的参数记作 $W_{cls}$，那么：

$$
\frac{\partial L}{\partial W_{cls}}
$$

表示分类头参数发生微小变化时，Loss 会如何变化。

同理，梯度还会继续经过：

- Bounding Box Head。
- Transformer Decoder。
- Transformer Encoder。
- Feature Projection。
- ResNet-50 Backbone 中参与训练的层。

最终得到这些参数的梯度。

### 14.3 Hungarian Matching 为什么不需要反向传播？

这一点非常关键。

匹配算法做的是：

$$
预测结果\rightarrow代价矩阵\rightarrow离散匹配索引
$$

例如：

$$
Query17\leftrightarrow GT1
$$

这个匹配结果本身是离散的索引，不是一个需要训练的神经网络模块。

官方代码中的 HungarianMatcher 使用 no-grad，匹配时不建立梯度计算图。

但是，**这不代表匹配后的 Loss 没有梯度**。

匹配结果确定以后，仍然会从被选中的预测框和分类 logits 计算可微分的 Loss：

$$
L_{bbox}(\hat b_{17},b_1)
$$

$$
L_{cls}(pred_{17},c_1)
$$

梯度可以从这些 Loss 一直回传到产生 Query 17 预测结果的整个网络。

可以把它理解为：

1. Hungarian Matching 负责决定监督对象。
2. Loss 负责衡量监督对象的预测误差。
3. Backward 负责根据误差调整神经网络参数。

### 14.4 匹配与未匹配 Query 的梯度有什么区别？

| Query 类型 | 分类 Loss | Box Loss | 是否产生梯度 |
|---|---|---|---|
| 匹配 GT 的 Query | 对应真实类别 | L1 + GIoU | 是 |
| 未匹配 GT 的 Query | no-object | 不计算 | 是，来自分类 Loss |

未匹配 Query 不是完全没有梯度。

它们仍然通过 no-object 分类监督，学习降低前景类别概率。

但由于没有对应 GT，不能直接计算它们的 Bounding Box 回归误差。

### 14.5 完整的反向传播路径

![DETR 前向传播与反向传播路径](./assets/detr-forward-backward.svg)

在 DETR 中可以把反向路径概括为：

$$
L_{total}
\rightarrow Prediction\ Heads
\rightarrow Decoder
\rightarrow Encoder
\rightarrow Projection
\rightarrow Backbone
$$

注意，这个路径描述的是可微分的模型计算图。Hungarian Matching 只负责确定匹配索引，不在梯度路径中。

### 14.6 优化器如何更新参数？

反向传播只负责计算梯度，不会自动修改参数。

真正更新参数的是 Optimizer。

原始 DETR 使用 AdamW：

$$
\theta_{t+1}=
Optimizer(\theta_t,\nabla_\theta L)
$$

训练代码的核心顺序为：

~~~python
# 清除上一个 iteration 的梯度
optimizer.zero_grad()

# 反向传播，计算所有可训练参数的梯度
losses.backward()

# 梯度裁剪，限制梯度范数
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=0.1
)

# AdamW 根据梯度更新参数
optimizer.step()
~~~

这里的 0.1 是原始 DETR 官方训练脚本中的默认梯度裁剪阈值。

官方实现还为 Backbone 和其他模块设置了不同的学习率：

| 参数组 | 默认学习率 |
|---|---:|
| Transformer、Projection、Prediction Heads | $1\times10^{-4}$ |
| Backbone | $1\times10^{-5}$ |

Backbone 使用较小学习率，是为了避免微调过程中对预训练特征造成过大的破坏。

---

## 15. DETR 的完整训练流程

现在从网络内部回到训练工程本身，看看一个 DETR 模型是如何从数据集开始逐渐训练出来的。

![DETR 完整训练流程](./assets/detr-training-pipeline.svg)

### 15.1 数据准备与标注

训练数据集中的每张图片都需要对应目标标注：

- 图片文件。
- 每个目标的类别 ID。
- 每个目标的 Bounding Box。

原始 DETR 使用 COCO 格式。数据加载后，会将 Bounding Box 转换为归一化的 $(c_x,c_y,w,h)$ 格式。

注意：训练时的数据增强不仅改变图片，也必须同步变换 GT 框。

### 15.2 数据增强与 Batch 组织

原始 DETR 的训练增强包括：

1. Random Horizontal Flip。
2. 多尺度 Random Resize。
3. Random Crop。
4. Crop 后再次 Resize。
5. ToTensor 和 Normalize。

原始官方 COCO 训练配置中，短边 Resize 尺寸从 480～800 的列表中随机选择，长边最大 1333。

由于同一个 Batch 中图片尺寸可能不同，官方实现使用 NestedTensor 进行 Padding，并生成 Padding Mask。

### 15.3 每个 Iteration 的训练过程

一个 Batch 进入训练后，执行以下步骤：

<list connector="solid" marker="number" gap={2}>
  <list-item>
    **加载数据**

    获取图片和 GT，完成增强、归一化、Padding。
  </list-item>
  <list-item>
    **前向传播**

    Image → ResNet → Projection → Encoder → Decoder → 分类和框预测。
  </list-item>
  <list-item>
    **Hungarian Matching**

    为每张图片分别计算匹配代价矩阵，确定 Query 与 GT 的一对一对应关系。
  </list-item>
  <list-item>
    **计算 Loss**

    分类 CE、Bounding Box L1、GIoU，以及五层辅助 Decoder Loss。
  </list-item>
  <list-item>
    **反向传播**

    计算网络各可训练参数的梯度。
  </list-item>
  <list-item>
    **梯度裁剪和参数更新**

    Gradient Clipping → AdamW 更新参数。
  </list-item>
  <list-item>
    **进入下一个 Batch**

    不断重复上述步骤，直到完成当前 Epoch。
  </list-item>
</list>

### 15.4 一个 Epoch 完成后做什么？

原始 DETR 训练脚本的流程为：

1. 完成训练集所有 Batch 的参数更新。
2. 执行学习率调度器。
3. 保存 Checkpoint。
4. 在验证集上执行评估。
5. 记录训练 Loss、验证指标等日志。
6. 进入下一个 Epoch。

官方默认配置中：

| 参数 | 默认值 |
|---|---:|
| Epochs | 300 |
| Batch Size | 2 |
| Optimizer | AdamW |
| Backbone LR | $1e-5$ |
| 其他模块 LR | $1e-4$ |
| Weight Decay | $1e-4$ |
| LR Drop | Epoch 200 |
| Gradient Clip | 0.1 |

这些是原始官方仓库的参考配置，不是所有 DETR 变体和数据集都应该照搬的最佳配置。

### 15.5 训练代码主干

把官方训练过程简化后，可以写成：

~~~python
for epoch in range(num_epochs):

    model.train()
    criterion.train()

    for samples, targets in train_loader:

        samples = samples.to(device)
        targets = move_targets_to_device(targets)

        # 1. 前向传播
        outputs = model(samples)

        # 2. 匈牙利匹配 + 计算各项 Loss
        loss_dict = criterion(outputs, targets)

        # 3. 根据权重组合总 Loss
        losses = sum(
            loss_dict[k] * criterion.weight_dict[k]
            for k in loss_dict
            if k in criterion.weight_dict
        )

        # 4. 清除旧梯度
        optimizer.zero_grad()

        # 5. 反向传播
        losses.backward()

        # 6. 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 0.1
        )

        # 7. 更新模型参数
        optimizer.step()

    # Epoch 结束：学习率调整、保存模型、验证
    lr_scheduler.step()
    save_checkpoint(model, optimizer)
    evaluate(model, val_loader)
~~~

这就是 DETR 训练的核心循环。

---

## 16. DETR 的推理流程：训练好的模型如何检测目标？

训练完成后，我们得到了模型参数。

现在输入一张从未见过的图片，模型如何直接输出检测结果？

这里要先明确：**推理阶段没有 GT，也不需要计算 Loss。**

![DETR 推理流程](./assets/detr-inference-pipeline.svg)

### 16.1 输入图片与预处理

推理时，首先执行和训练验证阶段相同类型的图像预处理：

- Resize，保持宽高比。
- ToTensor。
- Normalize。
- 如果 Batch 内图片大小不一致，则进行 Padding 和 Mask。

原始 DETR 的 COCO 验证配置将短边 Resize 到 800，长边限制为 1333。

与训练不同的是，推理不使用 Random Horizontal Flip 和 Random Crop 这类随机增强。

### 16.2 前向传播得到 100 个预测

模型执行：

$$
Image\rightarrow Backbone
\rightarrow Transformer
\rightarrow Prediction\ Heads
$$

得到：

$$
pred\_logits\in\mathbb R^{100\times92}
$$

$$
pred\_boxes\in\mathbb R^{100\times4}
$$

此时每个 Query 都对应：

- 一个分类 Logits 向量。
- 一个归一化 Bounding Box。

### 16.3 Softmax 与类别选择

对 92 个分类 Logits 执行 Softmax：

$$
p_i=Softmax(pred\_logits_i)
$$

官方 PostProcess 会排除最后一个 no-object 类别，再从剩余前景类别中选择最大概率：

$$
score_i=\max_{c\in Classes}p_i(c)
$$

$$
label_i=\arg\max_{c\in Classes}p_i(c)
$$

这里有一个容易忽略的细节：

**官方 PostProcess 虽然排除了 no-object 类别的索引，但没有在这一步直接删除 no-object 概率最高的 Query。**

例如某个 Query：

| 类别 | Softmax 概率 |
|---|---:|
| 植物 A | 0.02 |
| 植物 B | 0.01 |
| 其他前景类别 | 0.02 |
| no-object | 0.95 |

它的最高前景分数仍然只有 0.02。

因此，实际应用中通常可以通过置信度阈值把这种低置信度预测过滤掉。

### 16.4 Bounding Box 坐标还原

模型输出：

$$
(c_x,c_y,w,h)\in[0,1]^4
$$

首先转换为：

$$
(x_1,y_1,x_2,y_2)
$$

再根据原图宽高还原为像素坐标：

$$
[x_1W,y_1H,x_2W,y_2H]
$$

官方 PostProcess 接收每张图片的原始尺寸，完成坐标缩放。

这样得到的就是可以直接绘制在原始图片上的检测框。

### 16.5 是否需要 NMS？

不需要传统 NMS。

原始 DETR 的设计是让 Query 在训练阶段通过一对一匹配学习集合预测。

推理阶段：

1. 计算每个 Query 的类别分数。
2. 得到对应的 Bounding Box。
3. 根据应用需求设置置信度阈值。
4. 输出符合条件的检测结果。

官方 PostProcess 本身不执行 NMS，也不固定使用某个置信度阈值。

如果实际部署时又额外使用 NMS，那是应用层增加的后处理，并不是原始 DETR 的必要步骤。

### 16.6 推理代码主干

~~~python
model.eval()

with torch.no_grad():

    # 1. 前向传播
    outputs = model(samples)

    # 2. 分类概率
    prob = outputs["pred_logits"].softmax(-1)

    # 3. 排除 no-object 类别后选择最高前景类别
    scores, labels = prob[..., :-1].max(-1)

    # 4. cxcywh 转换为 xyxy
    boxes = box_cxcywh_to_xyxy(
        outputs["pred_boxes"]
    )

    # 5. 根据原始图片尺寸还原坐标
    boxes = boxes * scale_factors

    # 6. 应用层根据阈值筛选
    keep = scores > confidence_threshold

    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]
~~~

上面最后一步的阈值筛选是部署应用层的示意代码，并不是原始官方 PostProcess 中的固定操作。

---

## 17. 训练、验证和推理有什么区别？

这是理解 DETR 实际使用方式时非常重要的一张对照表。

首先要区分三个概念：

- Training：训练模型参数。
- Validation：验证模型效果，验证集有 GT。
- Inference：部署时输入未知图片，通常没有 GT。

| 对比项 | Training | Validation | Deployment Inference |
|---|---|---|---|
| 是否有 GT | 有 | 有 | 没有 |
| 模型模式 | train | eval | eval |
| 随机数据增强 | 有 | 无 | 无 |
| 前向传播 | 有 | 有 | 有 |
| Hungarian Matching | 有 | 计算验证 Loss 时有 | 无 |
| Loss 计算 | 有 | 可以计算 | 无 |
| Backward | 有 | 无 | 无 |
| Optimizer 更新 | 有 | 无 | 无 |
| PostProcess | 通常不用于训练 Loss | 有 | 有 |
| NMS | 不需要 | 不需要 | 不需要 |

### 17.1 为什么验证阶段也可能执行 Hungarian Matching？

原始 DETR 的官方 evaluate 函数有一个容易忽略的地方：

它在 model.eval() 和 no-grad 环境下，仍然会调用 criterion。

为什么？

因为验证集同样有 GT，可以计算验证 Loss，用于观察模型在未参与训练的数据上的表现。

但这时：

- 不进行反向传播。
- 不执行 Optimizer 更新。
- Hungarian Matching 只用于计算验证损失。
- 同时使用 PostProcess 将预测框转换为 COCO 评估需要的格式，计算 AP 等指标。

所以，**验证阶段可以执行 Matching 和 Loss，但它不是参数训练过程。**

### 17.2 为什么纯推理不需要 Matching？

因为模型训练完成后，已经学习到了如何利用 Query 产生目标预测。

部署时只需要：

$$
Image\rightarrow Model
\rightarrow Prediction
\rightarrow PostProcess
$$

没有 GT，就没有办法计算预测与真实目标的匹配代价。

也没有必要执行 Hungarian Matching。

这也是 DETR 能够端到端推理的重要原因之一。

### 17.3 model.eval() 和 torch.no_grad() 是一回事吗？

不是。

- model.eval()：切换模型内部模块的运行模式，例如 Dropout、BatchNorm。
- torch.no_grad()：关闭当前计算过程的梯度记录，减少推理阶段的显存和计算开销。

两者解决的是不同问题。

推理时通常同时使用：

~~~python
model.eval()

with torch.no_grad():
    outputs = model(images)
~~~

---

## 18. DETR 完整 Tensor Shape 汇总

假设输入图片为 $800\times1280$，使用标准 DETR-R50，COCO 官方类别配置：

| 阶段 | 操作 | 输出 Shape |
|---|---|---|
| Input | Resize + Normalize | $[B,3,800,1280]$ |
| Backbone | Conv1 | $[B,64,400,640]$ |
| Backbone | MaxPool | $[B,64,200,320]$ |
| Backbone | Layer1 | $[B,256,200,320]$ |
| Backbone | Layer2 | $[B,512,100,160]$ |
| Backbone | Layer3 | $[B,1024,50,80]$ |
| Backbone | Layer4 | $[B,2048,25,40]$ |
| Projection | $1\times1$ Conv | $[B,256,25,40]$ |
| Flatten | Reshape + Transpose | $[B,1000,256]$ |
| Position | 2D Sine Encoding | $[B,1000,256]$ |
| Encoder | Self-Attention × 6 | $[B,1000,256]$ |
| Memory | Encoder 输出 | $[B,1000,256]$ |
| Query Embedding | 可学习参数 | $[100,256]$ |
| Decoder Content | 全零初始化 | $[B,100,256]$ |
| Decoder | Self-Attention / Cross-Attention / FFN × 6 | $[B,100,256]$ |
| Decoder Stack | 六层中间输出 | $[6,B,100,256]$ |
| Class Head | Linear | $[B,100,92]$ |
| Box Head | 三层 MLP + Sigmoid | $[B,100,4]$ |
| PostProcess | 坐标转换 | Boxes / Labels / Scores |

整个 DETR 最关键的维度变化可以概括为：

$$
[B,3,800,1280]
\rightarrow[B,2048,25,40]
\rightarrow[B,1000,256]
\rightarrow[B,100,256]
$$

最终输出：

$$
pred\_logits:[B,100,92]
$$

$$
pred\_boxes:[B,100,4]
$$

---

## 19. 原始 DETR 的优点与局限

### 14.1 优点

1. **整体结构简洁**：不需要 Anchor、Proposal 和传统 NMS。
2. **集合预测**：通过一对一匹配直接学习目标集合。
3. **全局关系建模**：Encoder 可以在整张图像范围内进行特征交互。
4. **实例级查询**：Decoder 的 Object Queries 能够从图像 Memory 中提取实例级特征。
5. **扩展性较好**：可以在原有结构上增加 Mask Head，扩展到分割任务。

### 14.2 局限

**第一，单尺度特征对小目标不够友好。**

标准 DETR-R50 只使用 ResNet 最后一层的 1/32 特征图。对于 $800\times1280$ 输入，特征图只有 $25\times40$，空间位置总数为 1000。

浅层的高分辨率特征没有直接进入检测 Transformer，细小目标可能在多次下采样后丢失细节。

**第二，全局 Attention 的计算量随 Token 数量平方增长。**

Encoder Self-Attention 的主要关系矩阵大小为：

$$
N\times N
$$

如果输入分辨率提高，Token 数量随空间面积增长，Attention 矩阵的元素数量会以平方速度增长。

例如，在 $640\times640$ 输入下：

- 1/32 单尺度：$20\times20=400$ 个 Token。
- 1/8、1/16、1/32 三尺度：$80\times80+40\times40+20\times20=8400$ 个 Token。

如果直接对所有多尺度 Token 执行全局 Self-Attention：

$$
\frac{8400^2}{400^2}=441
$$

Attention 矩阵规模约为原来的 441 倍。这也是后来研究稀疏 Attention 和多尺度高效融合的重要原因之一。

**第三，Query 数量限制最大预测目标数。**

标准 DETR-R50 默认只有 100 个 Query，因此每张图片最多只有 100 个预测槽位。如果图像中有超过 100 个需要检测的目标，就必须重新设置更大的 Query 数量并训练模型。

对于密集植物检测这类单张图可能包含数百个实例的任务，100 个 Query 显然不够用。增加 Query 数量虽然可以提高预测上限，但也会增加 Decoder 计算量，并不意味着模型可以不经实验就稳定处理更密集的目标。

**第四，原始 DETR 的训练收敛相对较慢。**

原始论文指出，DETR 的训练周期相较当时一些成熟检测器更长。这也是后续工作重点改进的方向之一。

---

## 20. 原始 DETR 的一个变体：DC5

除了标准 R50，原始代码还支持 DETR-R50-DC5。

标准 R50 的最后一个 Stage 使用 stride 2 下采样，整体输出步长为 32。

DC5 会将 ResNet 最后一个 Stage 的下采样替换为膨胀卷积，输出步长变成 16。

对于 $800\times1280$ 输入：

| 配置 | 输出步长 | Backbone 输出空间尺寸 | Token 数量 |
|---|---:|---:|---:|
| DETR-R50 | 32 | $25\times40$ | 1000 |
| DETR-R50-DC5 | 16 | $50\times80$ | 4000 |

DC5 保留了更多空间细节，但 Encoder 的全局 Attention 也会显著增加计算量。

因此，本文前面所有主要维度推导都以**标准 DETR-R50（stride 32）**为准，不能把 DC5 的输出尺寸与标准 R50 混用。

---

## 21. DETR 的分割扩展：从 Box 到 Mask

原始论文还展示了将 DETR 扩展到 Panoptic Segmentation 的方式。

标准检测版只预测：

- 类别。
- Bounding Box。

分割版本则增加 Mask Head：

1. 使用 Object Query 与 Encoder 的图像特征生成 Query-to-Image Attention Map。
2. 将 Query 级信息与高分辨率 Backbone 特征结合。
3. 通过卷积和逐级上采样生成每个 Query 对应的 Mask。

分割版本需要使用 Backbone 的多层特征，因此会返回 Layer1～Layer4，而不是像标准检测版一样只使用 Layer4。

这一扩展说明 DETR 的 Object Query 不只可以用于预测 Box，也可以作为实例级表示，进一步生成 Mask。

---

## 22. 如何阅读 DETR 官方源码？

建议按照数据流顺序阅读，而不是从仓库第一个文件开始逐行看。

| 阅读顺序 | 源码 | 重点 |
|---|---|---|
| 1 | main.py | 默认模型参数、训练参数和命令行配置 |
| 2 | datasets/coco.py | Resize、Crop、Normalize、类别和 Box 标签处理 |
| 3 | models/backbone.py | ResNet-50、输出层选择、FrozenBatchNorm |
| 4 | models/position_encoding.py | 二维 Sine Position Embedding |
| 5 | models/transformer.py | Encoder、Decoder、QKV、Position Embedding 的使用 |
| 6 | models/detr.py | 完整前向传播、分类头、框回归头和 PostProcess |
| 7 | models/matcher.py | Hungarian Matching 的代价矩阵 |
| 8 | util/box_ops.py | cxcywh 与 xyxy 转换、IoU 和 GIoU |
| 9 | models/segmentation.py | DETR 分割扩展 |

### 17.1 最值得先看的几个代码位置

**Transformer 的输入展平与 Query 初始化：**

models/transformer.py

~~~python
src = src.flatten(2).permute(2, 0, 1)
pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
mask = mask.flatten(1)

tgt = torch.zeros_like(query_embed)
~~~

这几行代码直接体现了：

- CNN 二维特征图如何变成 Token。
- 位置编码如何同步展平。
- 可学习 Query 如何扩展到 Batch。
- Decoder Content 为什么从全零开始。

**DETR 主体的预测路径：**

models/detr.py

~~~python
features, pos = self.backbone(samples)

src, mask = features[-1].decompose()

hs = self.transformer(
    self.input_proj(src),
    mask,
    self.query_embed.weight,
    pos[-1]
)[0]

outputs_class = self.class_embed(hs)
outputs_coord = self.bbox_embed(hs).sigmoid()
~~~

这段代码基本概括了标准 DETR 的前向数据流：

$$
Image\rightarrow Backbone\rightarrow Projection
\rightarrow Transformer\rightarrow Heads
$$

**Hungarian Matching：**

models/matcher.py

重点看分类代价、L1 代价、GIoU 代价，以及 linear_sum_assignment 的调用。

---

## 23. 总结：理解 DETR 最重要的是什么？

如果只记住原始 DETR 的核心数据流，可以记住下面这句话：

**Backbone 和 Encoder 把图片转换成带有全局上下文的图像 Memory；Decoder 使用固定数量的可学习 Object Queries，通过 Cross-Attention 从 Memory 中提取实例级特征；最后每个 Query 独立预测类别和 Bounding Box，再通过 Hungarian Matching 建立一对一监督。**

这条数据流也是理解后续 DETR 系列的重要基础。

后续模型的改进大多围绕几个问题展开：

- 如何获得更高质量的多尺度图像特征？
- 如何降低全局 Attention 的计算成本？
- 如何让 Query 初始化更好？
- 如何让框回归逐层精细化？
- 如何让模型训练更快、收敛更稳定？
- 如何提高密集目标和小目标检测能力？

这些问题也正是 Deformable DETR、DINO、RT-DETR、RF-DETR 和 DEIMv2 等后续工作的研究重点。

---

## 参考资料

1. Carion et al., [End-to-End Object Detection with Transformers, ECCV 2020](https://arxiv.org/abs/2005.12872)。
2. [原始 DETR 官方 GitHub 仓库](https://github.com/facebookresearch/detr)。
3. [models/transformer.py](https://github.com/facebookresearch/detr/blob/main/models/transformer.py)：Transformer Encoder、Decoder 和 Attention。
4. [models/detr.py](https://github.com/facebookresearch/detr/blob/main/models/detr.py)：检测模型主体、预测头、Loss 和 PostProcess。
5. [models/backbone.py](https://github.com/facebookresearch/detr/blob/main/models/backbone.py)：ResNet Backbone。
6. [models/position_encoding.py](https://github.com/facebookresearch/detr/blob/main/models/position_encoding.py)：位置编码。
7. [models/matcher.py](https://github.com/facebookresearch/detr/blob/main/models/matcher.py)：Hungarian Matching。
8. [datasets/coco.py](https://github.com/facebookresearch/detr/blob/main/datasets/coco.py)：COCO 数据处理和输入预处理。
9. [util/box_ops.py](https://github.com/facebookresearch/detr/blob/main/util/box_ops.py)：边界框格式转换和 IoU/GIoU。
10. [engine.py](https://github.com/facebookresearch/detr/blob/main/engine.py)：训练循环、验证流程和反向传播。
11. [main.py](https://github.com/facebookresearch/detr/blob/main/main.py)：优化器、学习率、训练 Epoch 和 Checkpoint 管理。
