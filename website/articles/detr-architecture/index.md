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

## 13. DETR 完整 Tensor Shape 汇总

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

## 14. 原始 DETR 的优点与局限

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

## 15. 原始 DETR 的一个变体：DC5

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

## 16. DETR 的分割扩展：从 Box 到 Mask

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

## 17. 如何阅读 DETR 官方源码？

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

## 18. 总结：理解 DETR 最重要的是什么？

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
