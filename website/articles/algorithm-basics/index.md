---
title: 通用基础知识：从算法原理到视觉模型应用
description: 持续整理机器学习与计算机视觉中常见的基础算法，先从 NMS 非极大值抑制和匈牙利算法讲起，结合数学原理、手算示例和视觉模型源码理解实际用途。
---

# 通用基础知识：从算法原理到视觉模型应用

## 阅读说明

这是一篇持续更新的基础知识文章，专门解释那些经常出现在机器学习、计算机视觉和算法工程中的通用概念。

这里不会直接从某个模型的网络结构开始，而是先把算法本身讲清楚，再回到视觉模型中理解它为什么出现、输入输出是什么、解决了什么问题，以及它在训练还是推理阶段发挥作用。

每个知识点尽量遵循以下结构：

1. **问题来源**：这个算法要解决什么问题，为什么需要它？
2. **基本原理**：从直观思想开始，再介绍数学定义。
3. **执行过程**：按照真实计算步骤拆解。
4. **具体示例**：使用简单数字或小规模矩阵手算。
5. **视觉模型应用**：结合目标检测、目标跟踪或其他视觉任务，解释它在工程中的位置。
6. **注意事项**：说明常见误解、适用条件和局限性。

目前先介绍两个知识点：

- NMS（Non-Maximum Suppression，非极大值抑制）
- Hungarian Algorithm（匈牙利算法，也称 Kuhn-Munkres 方法）

后续新增知识点时，直接在本文追加独立章节，保持相同的讲解方式。

---

## 1. NMS：非极大值抑制（Non-Maximum Suppression）

### 1.1 NMS 要解决什么问题？

先考虑一个目标检测模型：输入一张图片，模型判断图片中存在一只猫，并预测出了下面 5 个候选框。

这些框的位置不完全相同，但都围绕着同一只猫：

- 框 A：置信度 0.95
- 框 B：置信度 0.91
- 框 C：置信度 0.88
- 框 D：置信度 0.82
- 框 E：置信度 0.35

如果把模型产生的所有候选框直接作为最终结果，就会出现同一个物体被检测多次的情况。

这并不意味着模型真的看到了 5 只猫，而是模型对同一个目标产生了多个位置相近、重叠程度较高的候选预测。

**NMS 的任务就是：在这些高度重叠的候选框中，优先保留得分较高的框，抑制那些很可能属于同一个目标的重复框。**

这里有两个重要概念：

- **候选框（Candidate Boxes）**：模型原始输出的检测框。
- **重复检测（Duplicate Detections）**：多个候选框实际对应同一个物体。

NMS 通常属于检测模型的后处理过程。它不负责从图片中提取特征，也不负责回归框的位置，而是在模型已经产生候选框之后，对候选结果进行筛选。

### 1.2 NMS 依赖的基础：IoU

NMS 必须判断两个框是否足够重叠，才能认为它们可能对应同一个目标。

最常见的判断依据就是 IoU（Intersection over Union，交并比）。

假设有两个矩形框 A 和 B：

$$
IoU(A,B)=\frac{|A\cap B|}{|A\cup B|}
$$

其中：

- $|A\cap B|$：A 和 B 的交集面积。
- $|A\cup B|$：A 和 B 的并集面积。

IoU 的取值范围为：

$$
0\leq IoU(A,B)\leq 1
$$

- IoU = 0：两个框没有重叠。
- IoU 越接近 1：两个框重叠程度越高。
- IoU = 1：两个框完全重合。

#### 如何计算 IoU？

目标检测中常见的边界框格式是：

$$
B=(x_1,y_1,x_2,y_2)
$$

其中：

- $(x_1,y_1)$：左上角坐标。
- $(x_2,y_2)$：右下角坐标。

矩形面积：

$$
Area(B)=(x_2-x_1)(y_2-y_1)
$$

两个框交集的宽和高：

$$
w_{int}=\max(0,\min(x_2^A,x_2^B)-\max(x_1^A,x_1^B))
$$

$$
h_{int}=\max(0,\min(y_2^A,y_2^B)-\max(y_1^A,y_1^B))
$$

交集面积：

$$
Area(A\cap B)=w_{int}\times h_{int}
$$

并集面积：

$$
Area(A\cup B)=Area(A)+Area(B)-Area(A\cap B)
$$

最后得到 IoU：

$$
IoU(A,B)=
\frac{Area(A\cap B)}
{Area(A)+Area(B)-Area(A\cap B)}
$$

#### 一个简单的 IoU 例子

假设：

$$
A=(10,10,50,50)
$$

$$
B=(20,20,60,60)
$$

两个框的面积分别为：

$$
Area(A)=40\times40=1600
$$

$$
Area(B)=40\times40=1600
$$

交集区域为：

$$
(50-20)\times(50-20)=900
$$

并集面积：

$$
1600+1600-900=2300
$$

所以：

$$
IoU(A,B)=\frac{900}{2300}\approx0.3913
$$

这表示两个框的重叠程度约为 0.39。

### 1.3 标准 NMS 的核心思想

最常见的 NMS 是 Greedy NMS，也就是贪心式非极大值抑制。

它的核心逻辑非常简单：

> 每次选出当前置信度最高的框，将其保留；再计算它与其他候选框的 IoU，把重叠程度超过阈值的低分框删除。重复这个过程，直到没有候选框。

这里有两个不同的阈值，不要混淆：

| 参数 | 含义 | 作用 |
|---|---|---|
| Confidence Threshold | 置信度阈值 | 提前过滤分数过低的候选框 |
| IoU Threshold | NMS 的 IoU 阈值 | 判断两个框是否重叠得足够严重，需要抑制其中一个 |

NMS 的完整执行过程如下：

~~~mermaid
flowchart TD
    A["输入候选框、类别和置信度"] --> B["置信度阈值过滤"]
    B --> C["按置信度从高到低排序"]
    C --> D["取出当前最高分框"]
    D --> E["将该框加入最终结果"]
    E --> F["计算它与剩余候选框的 IoU"]
    F --> G{"IoU 是否大于阈值？"}
    G -->|"是"| H["删除重叠候选框"]
    G -->|"否"| I["保留该候选框进入下一轮"]
    H --> J{"是否还有候选框？"}
    I --> J
    J -->|"有"| D
    J -->|"没有"| K["输出保留的检测框"]
~~~

用伪代码表示：

~~~python
def nms(boxes, scores, iou_threshold):
    # 按置信度从高到低排序
    order = argsort(scores, descending=True)

    keep = []

    while order is not empty:
        # 当前最高分框
        best = order[0]
        keep.append(best)

        # 其余候选框
        rest = order[1:]

        # 计算 best 与所有剩余框的 IoU
        ious = IoU(boxes[best], boxes[rest])

        # 只保留 IoU 不超过阈值的框
        order = rest[ious <= iou_threshold]

    return keep
~~~

这段伪代码省略了置信度预过滤和类别分组，目的是突出 NMS 最核心的贪心抑制过程。

### 1.4 通过具体数字走一遍 NMS

现在使用 3 个候选框，手动执行一次 NMS。

假设它们属于同一个类别：

| 候选框 | 坐标 $(x_1,y_1,x_2,y_2)$ | 置信度 |
|---|---|---:|
| A | (10, 10, 50, 50) | 0.95 |
| B | (12, 12, 48, 48) | 0.90 |
| C | (40, 10, 80, 50) | 0.85 |

设置：

- Confidence Threshold = 0.25
- IoU Threshold = 0.5

三个候选框都通过置信度过滤，并且已经按照分数从高到低排列。

**第一轮：选择 A**

A 的置信度最高，为 0.95，因此保留 A。

计算 A 与 B 的 IoU：

B 完全位于 A 内部：

$$
IoU(A,B)=\frac{36\times36}{40\times40}
=\frac{1296}{1600}=0.81
$$

因为：

$$
0.81>0.5
$$

所以 B 被抑制。

再计算 A 与 C 的 IoU：

交集面积：

$$
(50-40)\times(50-10)=400
$$

并集面积：

$$
1600+1600-400=2800
$$

因此：

$$
IoU(A,C)=\frac{400}{2800}\approx0.143
$$

因为：

$$
0.143<0.5
$$

所以 C 保留，进入下一轮。

**第二轮：选择 C**

当前剩余候选框只有 C，因此保留 C。

最终结果：

| 候选框 | 原始置信度 | NMS 结果 |
|---|---:|---|
| A | 0.95 | 保留 |
| B | 0.90 | 抑制 |
| C | 0.85 | 保留 |

<badge color="success">最终保留 A 和 C</badge>

这就是一次完整的 NMS。

#### 一个很重要的细节：NMS 不会把框合并

标准 Hard NMS 做的是：

- 保留一个候选框。
- 删除与它重叠过高的其他候选框。

它不会把 A 和 B 的坐标取平均，也不会重新计算一个更准确的框。

例如 A 和 B 都围绕同一目标，NMS 最终直接保留 A，而不是生成一个新的框：

$$
B_{new}=\frac{B_A+B_B}{2}
$$

后面会介绍 Soft-NMS、Weighted Boxes Fusion 等相关方法，它们的处理方式与标准 NMS 不同。

### 1.5 NMS 是按类别执行，还是所有类别一起执行？

这是实际使用时非常重要的问题。

假设同一个位置存在两个候选框：

- 框 A：类别为猫，置信度 0.95。
- 框 B：类别为狗，置信度 0.90。
- 两个框的 IoU = 0.85。

如果不区分类别，A 会直接抑制 B。

但这两个框预测的是不同类别，不能简单地认为它们是重复检测。

因此，常见检测流程采用 **Class-aware NMS（类别感知 NMS）**：

- 猫类别内部执行 NMS。
- 狗类别内部执行 NMS。
- 不同类别之间不互相抑制。

另一种方式是 **Class-agnostic NMS（类别无关 NMS）**：

- 不区分类别。
- 所有候选框统一进行抑制。

两者的区别：

| 类型 | 是否区分类别 | 典型用途 |
|---|---|---|
| Class-aware NMS | 是 | 常规多类别检测 |
| Class-agnostic NMS | 否 | 希望不同类别的重叠框也互相抑制的任务 |

需要注意，基础算子 torchvision.ops.nms 只接收 boxes、scores 和 IoU threshold，并不直接接收类别标签。若要按类别执行，可以逐类调用 NMS，或使用 [torchvision.ops.batched_nms](https://docs.pytorch.org/vision/main/generated/torchvision.ops.batched_nms.html)。

### 1.6 IoU Threshold 如何影响最终结果？

IoU Threshold 控制 NMS 对重叠框的抑制力度。

假设两个框的 IoU 为 0.6：

- 阈值为 0.5：0.6 大于 0.5，低分框会被抑制。
- 阈值为 0.7：0.6 不大于 0.7，两个框都会保留。

因此：

| IoU Threshold | 抑制力度 | 可能出现的问题 |
|---|---|---|
| 较低 | 更强 | 相邻但属于不同目标的框容易被删除 |
| 较高 | 更弱 | 同一个目标可能残留多个重复框 |

这不是越高越好，也不是越低越好，需要结合数据集的目标密度、目标尺寸、遮挡情况和检测框质量调整。

#### NMS 在密集目标场景中的局限

NMS 默认使用一个假设：

> 两个框重叠程度很高时，它们很可能对应同一个真实目标。

但这个假设并不总是成立。

例如两株紧挨着的植物，或者两个人在图像中发生遮挡，它们本身就可能产生高度重叠的真实标注框。

此时即使两个预测框分别对应两个真实目标，也可能因为 IoU 超过阈值而被 NMS 删除一个。

所以，NMS 的问题不一定是模型没有检测到目标，而可能是后处理阶段把正确的检测框抑制掉了。

调参时需要同时观察：

- 重复框是否过多。
- 相邻目标是否被误删。
- 置信度阈值是否过滤掉弱小目标。
- 不同类别是否需要独立执行 NMS。

### 1.7 NMS 在视觉模型中如何应用？

现在回到目标检测模型，看看 NMS 实际处于哪一个环节。

#### 1.7.1 在 YOLO 中的应用

以常见的 YOLO One-to-Many 检测流程为例：

1. Backbone 和 Neck 提取多尺度特征。
2. Detect Head 在多个位置产生候选框。
3. 根据类别概率和目标置信度得到候选检测结果。
4. 过滤低置信度候选框。
5. 对剩余候选框执行 NMS。
6. 输出最终检测结果。

~~~mermaid
flowchart TD
    A["输入图片"] --> B["Backbone"]
    B --> C["Neck"]
    C --> D["Detect Head"]
    D --> E["大量候选框和类别分数"]
    E --> F["Confidence Filtering"]
    F --> G["NMS"]
    G --> H["最终检测框"]
~~~

YOLO 之所以常常需要 NMS，是因为传统的 One-to-Many 检测头会为同一个目标产生多个候选预测。

NMS 负责在这些候选预测中筛选出更合适的结果。

**注意：不要把 NMS 理解为 YOLO 网络中的一个普通卷积模块。** 在传统推理流程中，它是模型输出之后的后处理算法；导出时也可能被单独放在 ONNX/TensorRT 图外，或根据部署方案集成到图中。

#### 1.7.2 YOLO26 是否一定需要 NMS？

不能简单地说 YOLO26 完全不需要 NMS。

以 Ultralytics 当前官方文档描述的 YOLO26 为例，它同时具有：

- One-to-Many Head：为一个目标产生多个候选预测。
- One-to-One Head：学习为一个目标产生一个预测。

官方文档给出的推理选择：

| 推理选择 | 使用的检测头 | 是否执行传统 NMS |
|---|---|---|
| 默认 nms=None | One-to-Many | 是 |
| nms=True | One-to-Many | 是，可在支持的导出格式中嵌入 |
| nms=False | One-to-One | 否 |

也就是说，YOLO26 的端到端设计提供了 NMS-free 推理路径，但默认推理路径仍然可以使用传统 NMS。

这也说明：判断模型是否使用 NMS，不能只看模型名称，还要检查检测头、推理参数和导出配置。

#### 1.7.3 DETR 为什么不需要传统 NMS？

原始 DETR 与传统 YOLO 的预测方式不同。

传统 One-to-Many 检测器会为同一个目标产生多个候选框，因此需要 NMS 去除重复检测。

而 DETR 把检测看成一个集合预测问题：

- 使用固定数量的 Object Queries。
- 训练阶段使用 Hungarian Matching，让不同 Query 与 GT 一对一匹配。
- 未匹配 Query 学习预测 no-object。
- 通过一对一监督，促使不同 Query 学习负责不同目标。

因此，原始 DETR 的标准推理流程不需要再执行传统 NMS。

这里需要区分两个算法的作用：

- Hungarian Matching：训练阶段建立 Query 与 GT 的一对一监督关系。
- NMS：传统检测器推理阶段抑制重复候选框。

它们解决的问题相关，但不是同一个算法，也不是在同一个阶段执行。

### 1.8 NMS 小结

NMS 的核心可以总结为：

1. 输入一组候选框及其置信度。
2. 根据置信度排序。
3. 保留当前最高分框。
4. 计算它与其他候选框的 IoU。
5. 删除超过 IoU 阈值的低分框。
6. 重复执行，得到最终检测结果。

它是一种基于局部贪心策略的后处理算法，简单、速度快，但对阈值和目标重叠情况比较敏感。

---

## 2. 匈牙利算法（Hungarian Algorithm）

### 2.1 匈牙利算法要解决什么问题？

先不考虑计算机视觉。

假设有 3 名员工和 3 项工作，每名员工完成不同工作的成本不同。

| | 工作 1 | 工作 2 | 工作 3 |
|---|---:|---:|---:|
| 员工 A | 4 | 1 | 3 |
| 员工 B | 2 | 0 | 5 |
| 员工 C | 3 | 2 | 2 |

现在需要给每名员工分配一项工作，并满足：

1. 每名员工只能分配一项工作。
2. 每项工作只能分配给一名员工。
3. 所有分配的总成本尽可能低。

应该如何分配？

如果只是逐行选择最小值，可能导致多个员工都想选择同一项工作，出现冲突。

因此，需要一种算法，能够在满足一对一约束的同时，找到**总成本最小的全局分配方案**。

这就是 Assignment Problem（指派问题），匈牙利算法是求解该问题的经典算法之一。

### 2.2 从二分图理解一对一匹配

指派问题可以用 Bipartite Graph（二分图）表示。

二分图包含两个不同的节点集合：

- 左侧：员工。
- 右侧：工作。

每条边表示一种可能的分配方式，边上的数字表示分配成本。

~~~mermaid
flowchart LR
    subgraph L["左侧：员工"]
        A["员工 A"]
        B["员工 B"]
        C["员工 C"]
    end
    subgraph R["右侧：工作"]
        X["工作 1"]
        Y["工作 2"]
        Z["工作 3"]
    end
    A ---|"4"| X
    A ---|"1"| Y
    A ---|"3"| Z
    B ---|"2"| X
    B ---|"0"| Y
    B ---|"5"| Z
    C ---|"3"| X
    C ---|"2"| Y
    C ---|"2"| Z
~~~

我们的目标是从所有可能的边中选择若干条边，并满足：

- 每个左侧节点最多连接一条被选中的边。
- 每个右侧节点最多连接一条被选中的边。
- 在需要完整指派的方阵问题中，每个节点都要恰好被分配一次。
- 所有被选中边的成本之和最小。

这就是一对一匹配。

### 2.3 数学表达：寻找全局最优分配

假设有 n 个待分配对象和 n 个目标位置，成本矩阵为：

$$
C\in\mathbb{R}^{n\times n}
$$

其中：

$$
C_{ij}
$$

表示将第 i 个对象分配给第 j 个目标位置的成本。

定义一个二值变量：

$$
x_{ij}\in\{0,1\}
$$

如果对象 i 被分配给目标 j，则：

$$
x_{ij}=1
$$

否则：

$$
x_{ij}=0
$$

目标函数：

$$
\boxed{
\min\sum_{i=1}^{n}\sum_{j=1}^{n}C_{ij}x_{ij}
}
$$

约束条件：

每个对象只能分配一次：

$$
\sum_{j=1}^{n}x_{ij}=1
\quad \forall i
$$

每个目标也只能分配一次：

$$
\sum_{i=1}^{n}x_{ij}=1
\quad \forall j
$$

这三个条件共同构成了经典的最小成本指派问题。

如果成本代表收益，目标也可以变成最大化总收益；通常可以通过成本变换转成最小化问题。

### 2.4 为什么不能简单地贪心选择每一行的最小值？

来看一个反例：

$$
C=
\begin{bmatrix}
1 & 2 & 100\\
1 & 100 & 100\\
100 & 1 & 1
\end{bmatrix}
$$

如果从第一行开始贪心：

- 第一行选择第 1 列，成本为 1。
- 第二行不能再选择第 1 列，只能选择第 2 列或第 3 列，成本为 100。
- 第三行选择剩余的第 3 列，成本为 1。

总成本：

$$
1+100+1=102
$$

但如果采用下面的全局分配：

- 第一行选择第 2 列，成本为 2。
- 第二行选择第 1 列，成本为 1。
- 第三行选择第 3 列，成本为 1。

总成本：

$$
2+1+1=4
$$

显然：

$$
4<102
$$

这说明：

**每个对象单独看起来最好的选择，不一定能组成整体最好的分配方案。**

匈牙利算法解决的就是这种具有相互约束的全局分配问题。

### 2.5 匈牙利算法的核心原理

下面使用前面的员工和工作成本矩阵，演示经典匈牙利方法的基本步骤。

初始成本矩阵：

$$
C=
\begin{bmatrix}
4 & 1 & 3\\
2 & 0 & 5\\
3 & 2 & 2
\end{bmatrix}
$$

目标是从矩阵中选择 3 个元素：

- 每一行只能选一个。
- 每一列只能选一个。
- 选中的元素总和最小。

匈牙利算法的核心思想是：通过行、列变换，逐步构造一个便于寻找最优分配的零元素矩阵。

#### 第一步：每一行减去该行最小值

第一行最小值为 1：

$$
[4,1,3]-1=[3,0,2]
$$

第二行最小值为 0：

$$
[2,0,5]-0=[2,0,5]
$$

第三行最小值为 2：

$$
[3,2,2]-2=[1,0,0]
$$

得到：

$$
C_1=
\begin{bmatrix}
3 & 0 & 2\\
2 & 0 & 5\\
1 & 0 & 0
\end{bmatrix}
$$

为什么可以这么做？

因为每个完整分配方案都必须从每一行选择一个元素。

某一行的所有元素同时减去相同的数，所有完整分配方案的总成本都会减少同一个常数，因此最优分配方案不会改变。

#### 第二步：每一列减去该列最小值

现在观察每一列：

- 第一列最小值为 1。
- 第二列最小值为 0。
- 第三列最小值为 0。

第一列全部减去 1，其他列不变：

$$
C_2=
\begin{bmatrix}
2 & 0 & 2\\
1 & 0 & 5\\
0 & 0 & 0
\end{bmatrix}
$$

同理，完整分配中每一列也必须选择一个元素，因此列减法同样不会改变最优分配关系。

#### 第三步：用尽可能少的直线覆盖所有零元素

现在矩阵中存在以下零元素：

- 第一行第二列。
- 第二行第二列。
- 第三行第一列。
- 第三行第二列。
- 第三行第三列。

尝试用横线和竖线覆盖所有零元素。

可以使用：

- 一条横线覆盖第三行。
- 一条竖线覆盖第二列。

一共只需要 2 条线：

$$
2<3
$$

这里矩阵阶数为 3。

为什么需要关注线的数量？

如果能够用 n 条线覆盖所有零元素，就说明可以找到 n 个互不同行、互不同列的独立零元素，从而完成一对一分配。

当前只需要 2 条线，还不能得到完整的 3 个独立零元素，因此需要继续调整矩阵。

#### 第四步：寻找没有被直线覆盖的最小元素

当前未被覆盖的元素是：

$$
\begin{bmatrix}
2 & 2\\
1 & 5
\end{bmatrix}
$$

最小值为：

$$
m=1
$$

执行两种操作：

1. 所有未被覆盖的元素减去 1。
2. 两条覆盖线的交点元素加上 1。
3. 只被一条线覆盖的元素保持不变。

调整后：

$$
C_3=
\begin{bmatrix}
1 & 0 & 1\\
0 & 0 & 4\\
0 & 1 & 0
\end{bmatrix}
$$

这样会产生更多零元素，同时不会改变最优分配问题的解。

如果此时仍然无法找到 3 个独立零元素，就继续执行覆盖和调整步骤，直到能够完成分配。

#### 第五步：选择互不同行、互不同列的零元素

现在可以选择：

$$
\begin{bmatrix}
1 & \boxed{0} & 1\\
\boxed{0} & 0 & 4\\
0 & 1 & \boxed{0}
\end{bmatrix}
$$

对应分配：

- 员工 A → 工作 2。
- 员工 B → 工作 1。
- 员工 C → 工作 3。

回到最初的成本矩阵：

| 分配 | 原始成本 |
|---|---:|
| 员工 A → 工作 2 | 1 |
| 员工 B → 工作 1 | 2 |
| 员工 C → 工作 3 | 2 |
| **总成本** | **5** |

因此：

$$
L_{min}=1+2+2=5
$$

这就是匈牙利算法通过行列约简、零元素覆盖和矩阵调整，逐步找到全局最优指派的过程。

**注意：上面的行列约简是经典方阵匈牙利方法的教学演示。** 实际工程库可能使用经过优化的实现，不一定逐步执行与上述完全相同的代码流程。

### 2.6 非方阵怎么办？为什么 DETR 有 100 个 Query，却可能只有 3 个 GT？

前面讲解的是方阵：

$$
C\in\mathbb{R}^{n\times n}
$$

但实际视觉任务中，两个集合的数量往往不相等。

例如：

- 模型产生 100 个预测 Query。
- 图片中只有 3 个真实目标。

那么成本矩阵为：

$$
C\in\mathbb{R}^{100\times3}
$$

此时不需要强行让 100 个 Query 全部匹配 GT。

只需要：

- 每个 GT 被匹配一次。
- 一个 Query 最多匹配一个 GT。
- 从 100 个 Query 中选出 3 个不同的 Query。
- 其余 97 个 Query 保持未匹配状态。

因此，最终会得到 3 对匹配关系：

~~~mermaid
flowchart LR
    subgraph Q["100 个预测 Query"]
        Q1["Query 1"]
        Q2["Query 2"]
        Q3["Query 3"]
        QN["... Query 100"]
    end
    subgraph G["3 个真实目标"]
        G1["GT 1"]
        G2["GT 2"]
        G3["GT 3"]
    end
    Q1 -->|"匹配"| G2
    Q2 -->|"匹配"| G1
    QN -->|"匹配"| G3
~~~

上图只是说明一对一匹配关系，实际由成本矩阵决定匹配到哪些 Query。

对于矩形指派问题，常见求解库可以直接接收矩形成本矩阵，不需要先人为补成方阵。

### 2.7 使用 Python 求解指派问题

在实际工程中，通常不需要自己从头实现匈牙利算法，可以使用 SciPy 提供的线性和指派问题求解接口。

~~~python
import numpy as np
from scipy.optimize import linear_sum_assignment

# 行：预测对象
# 列：真实目标
cost_matrix = np.array([
    [4, 1, 3],
    [2, 0, 5],
    [3, 2, 2],
])

# 求解最小总成本的一对一分配
row_ind, col_ind = linear_sum_assignment(cost_matrix)

print("行索引:", row_ind)
print("列索引:", col_ind)

# 计算匹配后的总成本
total_cost = cost_matrix[row_ind, col_ind].sum()
print("总成本:", total_cost)
~~~

输出：

~~~text
行索引: [0 1 2]
列索引: [1 0 2]
总成本: 5
~~~

这里：

- row_ind 表示被匹配的行。
- col_ind 表示对应的列。
- 两个数组中相同位置的元素组成一对匹配关系。

例如：

$$
(0,1),(1,0),(2,2)
$$

分别表示：

- 第 0 行匹配第 1 列。
- 第 1 行匹配第 0 列。
- 第 2 行匹配第 2 列。

需要注意一个实现细节：

SciPy 的 linear_sum_assignment 求解的是 Linear Sum Assignment Problem（线性和指派问题）。其当前实现采用改进的 Jonker-Volgenant 算法，而不是逐步照搬上面展示的经典行列约简流程。

因此，理解算法原理时可以学习经典 Hungarian Method；使用 SciPy 时则应以该函数的实际实现和接口文档为准。

经典方阵匈牙利算法的时间复杂度通常为：

$$
O(n^3)
$$

对于工程中的矩形矩阵和具体库实现，实际复杂度与矩阵形状、实现算法有关。

### 2.8 匈牙利算法在视觉模型中如何应用？

匈牙利算法本身并不理解图片，也不理解什么是植物、车辆或行人。

它只接收一个成本矩阵，并根据矩阵中的数字，找到满足一对一约束的最优分配关系。

真正决定匹配含义的是：**成本矩阵是如何构造的。**

在视觉任务中，最典型的应用包括：

1. DETR：将模型预测与真实标注进行匹配。
2. 多目标跟踪：将当前帧检测结果与已有轨迹进行匹配。

#### 2.8.1 DETR：预测 Query 与 GT 的匹配

DETR 使用固定数量的 Object Queries。

例如一张图片有 3 个真实目标，模型有 100 个 Query。

每个 Query 都会输出：

- 类别预测。
- Bounding Box 预测。

现在的问题是：

Query 17 应该负责 GT 1，还是 GT 2？

Query 42 应该负责哪个 GT？

不能简单地按照 Query 的编号匹配，也不能只看分类分数。因为每个预测框的位置和类别都可能不同。

因此，DETR 为每个 Query 与每个 GT 计算一个匹配成本。

设：

- 第 i 个 Query 的预测类别概率为 $p_i$。
- 第 i 个 Query 的预测框为 $\hat b_i$。
- 第 j 个 GT 的类别为 $c_j$。
- 第 j 个 GT 的真实框为 $b_j$。

原始 DETR 的匹配成本由三部分组成：

**分类成本：**

$$
C_{class}(i,j)=-p_i(c_j)
$$

这里使用预测属于 GT 类别的概率，并取负值。概率越高，成本越低。

**边界框 L1 成本：**

$$
C_{bbox}(i,j)=\|\hat b_i-b_j\|_1
$$

两个框的坐标差异越大，成本越高。

**GIoU 成本：**

$$
C_{giou}(i,j)=-GIoU(\hat b_i,b_j)
$$

GIoU 越高，负值越小，匹配成本越低。

最终：

$$
\boxed{
C_{ij}=
\lambda_{class}C_{class}(i,j)
+\lambda_{bbox}C_{bbox}(i,j)
+\lambda_{giou}C_{giou}(i,j)
}
$$

原始 DETR 官方配置中的默认匹配权重为：

$$
\lambda_{class}=1,\quad
\lambda_{bbox}=5,\quad
\lambda_{giou}=2
$$

这里的三个系数是 **Matching Cost 的权重**，用于决定 Query 与 GT 如何配对，不要与配对完成后真正计算的分类、L1 和 GIoU 训练 Loss 权重混为一谈。原始 DETR 的默认配置中，匹配权重和对应框损失权重的数值有相同之处，但它们属于不同计算环节。

将所有 Query 和 GT 两两组合后，就得到了成本矩阵：

$$
C\in\mathbb{R}^{100\times3}
$$

然后通过匈牙利算法，找到总成本最小的一对一分配。

~~~mermaid
flowchart TD
    A["DETR 的 100 个 Object Queries"] --> C["构建 100 × 3 成本矩阵"]
    B["3 个 Ground Truth"] --> C
    C --> D["分类成本"]
    C --> E["Bounding Box L1 成本"]
    C --> F["GIoU 成本"]
    D --> G["加权得到总匹配成本"]
    E --> G
    F --> G
    G --> H["Hungarian Matching"]
    H --> I["3 对一对一匹配"]
    I --> J["匹配 Query 计算类别和框损失"]
    H --> K["其余 Query 作为 no-object 进行分类监督"]
~~~

这里有一个非常重要的细节：

**Hungarian Matching 只负责确定匹配关系，不直接负责计算最终训练 Loss。**

DETR 的训练过程是：

1. 前向传播得到 100 个 Query 的预测结果。
2. 计算 Query 与 GT 之间的成本矩阵。
3. 使用匈牙利算法确定一对一匹配。
4. 对匹配成功的 Query 计算分类和 Bounding Box Loss。
5. 对未匹配的 Query 使用 no-object 分类标签。
6. 根据 Loss 执行反向传播，更新模型参数。

原始 DETR 的 Matcher 使用 no-grad 计算匹配关系。匹配算法本身不参与梯度反向传播，梯度来自匹配完成后计算的可微分损失函数。

而在**推理阶段**，没有 GT，也不需要构造匹配成本矩阵，因此不再执行 Hungarian Matching。

#### 2.8.2 多目标跟踪：当前检测结果与历史轨迹匹配

除了 DETR，匈牙利算法还经常用于 Multi-Object Tracking（MOT，多目标跟踪）。

假设视频中有 3 个已经建立的目标轨迹：

- Track 1
- Track 2
- Track 3

新的一帧经过目标检测模型后，产生 3 个检测结果：

- Detection A
- Detection B
- Detection C

现在需要确定：

- 哪个检测结果属于 Track 1？
- 哪个检测结果属于 Track 2？
- 哪个检测结果属于 Track 3？

这就是数据关联（Data Association）问题。

通常先利用 Kalman Filter 等方法预测已有轨迹在当前帧的位置，然后计算每条轨迹与每个检测框之间的匹配成本。

例如使用 IoU 距离：

$$
C_{ij}=1-IoU(Track_i,Detection_j)
$$

IoU 越高，成本越低，说明检测框越可能属于该轨迹。

得到成本矩阵后，使用匈牙利算法寻找全局最优匹配。

~~~mermaid
flowchart TD
    A["上一帧的 Track 状态"] --> B["Kalman Filter 预测当前帧位置"]
    C["当前帧图片"] --> D["目标检测模型"]
    D --> E["当前帧 Detection"]
    B --> F["计算 Track 与 Detection 的匹配成本"]
    E --> F
    F --> G["Hungarian Matching"]
    G --> H["匹配成功：更新已有 Track"]
    G --> I["未匹配 Detection：可能创建新 Track"]
    G --> J["未匹配 Track：保持丢失状态或等待后续处理"]
~~~

例如 SORT（Simple Online and Realtime Tracking）就结合了：

- Kalman Filter：预测目标下一帧的位置。
- IoU：衡量预测轨迹框和检测框的重叠程度。
- Hungarian Algorithm：完成全局一对一数据关联。

这使得检测模型不仅能在单张图片中识别目标，还能在视频中为目标维持相对稳定的 ID。

需要注意：匈牙利算法只负责匹配。轨迹创建、轨迹删除、遮挡处理、ID 生命周期管理等逻辑由跟踪器的其他部分负责。

### 2.9 匈牙利算法的局限与使用注意事项

匈牙利算法能够找到给定成本矩阵下的最优分配，但这不代表最终匹配一定符合真实语义。

原因是：

**算法只能优化你提供的成本，不能判断成本设计是否合理。**

例如在目标跟踪中：

- 两个目标位置很近。
- 两个目标发生交叉。
- 某个目标被遮挡。
- 检测框位置出现较大偏差。

如果只使用 IoU 构造成本矩阵，可能出现错误匹配。

因此，实际跟踪算法还可能结合：

- Kalman Filter 的运动预测。
- 外观特征相似度。
- 运动距离。
- 类别约束。
- 匹配阈值和门控（Gating）。

另外，匈牙利算法求解的是一对一指派问题。它本身不会自动判断某个检测框是不是误检，也不会自动判断一个目标是否已经消失。对于允许未匹配对象的任务，需要由上层算法处理未匹配项，或在指派问题中设计合理的虚拟节点和代价。

### 2.10 匈牙利算法小结

匈牙利算法的核心可以总结为：

1. 准备两个需要匹配的集合。
2. 计算两个集合之间的匹配成本。
3. 构建成本矩阵。
4. 求解总成本最小的一对一分配。
5. 返回匹配索引，交给后续模块处理。

它并不局限于视觉任务，可以用于人员与岗位分配、任务调度、资源分配、目标跟踪以及 DETR 的训练匹配。

---

## 3. FPN + PAN：多尺度特征融合网络

### 3.1 为什么目标检测需要多尺度特征？

先从一个实际问题开始：同一张图片中，可能同时出现一辆汽车、一只猫和一只很小的鸟。

它们在图片中的尺寸差异很大：

- 汽车可能占据几百个像素。
- 猫可能占据几十到几百个像素。
- 远处的小鸟可能只有十几个像素。

如果检测器只使用一个尺度的特征图，就很难同时兼顾这些目标。

CNN 的一个重要特点是：随着网络不断向后传播，特征图的空间尺寸逐渐变小，而通道数通常逐渐增加。

例如输入一张 $640\times640$ 的图片，经过 ResNet-50 的不同 Stage 后，可以得到：

| Backbone Stage | 特征名称 | 相对步长（Stride） | 特征图尺寸 | 通道数 |
|---|---|---:|---:|---:|
| conv2_x | C2 | 4 | $160\times160$ | 256 |
| conv3_x | C3 | 8 | $80\times80$ | 512 |
| conv4_x | C4 | 16 | $40\times40$ | 1024 |
| conv5_x | C5 | 32 | $20\times20$ | 2048 |

这里的 Stride 表示特征图相对于输入图片的总下采样倍数。例如 C3 的 Stride=8，输入图片的宽、高分别缩小为原来的 $1/8$。

这些特征图有一个重要区别：

**浅层特征：空间分辨率高，细节和定位信息丰富，但语义表达相对弱。**

例如 C2、C3 仍保留较多边缘、纹理、轮廓和局部结构信息，但它们未必能够充分理解某个局部究竟属于植物、汽车还是背景。

**深层特征：空间分辨率低，语义信息更强，但精细的空间位置信息有所损失。**

例如 C5 经过多次卷积和下采样，具有更大的感受野，能够利用更广泛的上下文判断目标类别，但 $20\times20$ 的特征图很难精确表达非常细小的边界和局部结构。

这就产生了一个矛盾：

- 检测小目标，需要相对高分辨率的特征。
- 判断目标是什么，需要足够强的语义特征。
- 检测大目标，需要较大的感受野和上下文信息。

FPN 和 PAN 正是围绕这个矛盾设计的多尺度特征融合结构。

### 3.2 先理解几个容易混淆的名称

在介绍结构之前，先统一符号。

| 符号 | 含义 | 来源 |
|---|---|---|
| C2、C3、C4、C5 | Backbone 不同 Stage 输出的原始特征 | Backbone |
| P2、P3、P4、P5 | FPN 融合后得到的多尺度特征 | FPN |
| N2、N3、N4、N5 | 原始 PANet 底向上路径增强后生成的特征 | PANet 论文中的记号 |
| P3/8 | 步长为 8 的特征层，通常用于小目标检测 | 检测器配置 |
| P4/16 | 步长为 16 的特征层，通常用于中等尺度目标 | 检测器配置 |
| P5/32 | 步长为 32 的特征层，通常用于大尺度目标 | 检测器配置 |

注意：不同论文、模型和代码库不一定严格使用相同的命名方式。这里使用的是目标检测中最常见的一套记号。

另外，FPN 中的 Bottom-up Pathway 和 PAN 中的 Bottom-up Path Augmentation 不是一回事：

- FPN 的 Bottom-up Pathway 通常指 Backbone 自身从高分辨率到低分辨率的正常前向特征提取过程。
- PAN 的 Bottom-up Path Augmentation 是在 FPN 输出之后额外增加的一条从高分辨率向低分辨率传递信息的路径。

这个区别非常重要。

### 3.3 FPN：Feature Pyramid Network（特征金字塔网络）

<text></text>

FPN 最早由 Tsung-Yi Lin 等人在 2017 年的 CVPR 论文《Feature Pyramid Networks for Object Detection》中提出。

论文的核心想法是：

**利用 CNN 本身已经产生的多层级特征，通过自顶向下路径和横向连接，让不同分辨率的特征图都具有较强的语义信息。**

原始 FPN 由三个部分组成：

1. Backbone 的自底向上特征提取路径。
2. Top-down Pathway（自顶向下路径）。
3. Lateral Connections（横向连接）。

#### 3.3.1 整体结构

以 ResNet-50 为例：

~~~mermaid
flowchart TB
    IMG["输入图片 640 × 640"] --> BB["ResNet-50 Backbone"]
    BB --> C2["C2：256 × 160 × 160"]
    BB --> C3["C3：512 × 80 × 80"]
    BB --> C4["C4：1024 × 40 × 40"]
    BB --> C5["C5：2048 × 20 × 20"]

    C5 --> L5["1 × 1 Conv"]
    L5 --> M5["M5：256 × 20 × 20"]

    M5 --> U4["2 倍上采样"]
    C4 --> L4["1 × 1 Conv"]
    L4 --> A4["逐元素相加"]
    U4 --> A4
    A4 --> M4["M4：256 × 40 × 40"]

    M4 --> U3["2 倍上采样"]
    C3 --> L3["1 × 1 Conv"]
    L3 --> A3["逐元素相加"]
    U3 --> A3
    A3 --> M3["M3：256 × 80 × 80"]

    M3 --> U2["2 倍上采样"]
    C2 --> L2["1 × 1 Conv"]
    L2 --> A2["逐元素相加"]
    U2 --> A2
    A2 --> M2["M2：256 × 160 × 160"]

    M2 --> P2["3 × 3 Conv → P2"]
    M3 --> P3["3 × 3 Conv → P3"]
    M4 --> P4["3 × 3 Conv → P4"]
    M5 --> P5["3 × 3 Conv → P5"]
~~~

这张图表达了 FPN 的核心数据流：

- Backbone 先产生 C2、C3、C4、C5。
- 从最深层 C5 开始，逐级向高分辨率方向传播。
- 每一级都与 Backbone 中相同分辨率的特征进行融合。
- 最终得到 P2、P3、P4、P5。

#### 3.3.2 第一步：横向连接（Lateral Connection）

先看 Backbone 输出：

$
C_2\in\mathbb{R}^{B\times256\times160\times160}
$

$
C_3\in\mathbb{R}^{B\times512\times80\times80}
$

$
C_4\in\mathbb{R}^{B\times1024\times40\times40}
$

$
C_5\in\mathbb{R}^{B\times2048\times20\times20}
$

它们不仅空间尺寸不同，通道数也不同。

如果要直接把它们相加，首先必须让对应层的通道数一致。

因此，FPN 在每个 Backbone Stage 的输出上使用一个 $1\times1$ 卷积，将通道数统一到 256。

例如：

$
C_5:
[B,2048,20,20]
$

经过 $1\times1$ Conv：

$
L_5:
[B,256,20,20]
$

同理：

| 输入 | $1\times1$ Conv 后 |
|---|---|
| C2：$[B,256,160,160]$ | $[B,256,160,160]$ |
| C3：$[B,512,80,80]$ | $[B,256,80,80]$ |
| C4：$[B,1024,40,40]$ | $[B,256,40,40]$ |
| C5：$[B,2048,20,20]$ | $[B,256,20,20]$ |

这里的 $1\times1$ 卷积主要用于通道投影，不改变特征图的高和宽。

为什么使用 $1\times1$ 卷积，而不是直接截断通道或者简单取平均？

因为卷积可以通过可学习的权重，对输入通道进行线性组合，学习哪些通道信息应该保留、如何映射到统一的特征空间。

这一步只解决通道维度的问题，还没有完成多尺度融合。

#### 3.3.3 第二步：自顶向下路径（Top-down Pathway）

FPN 从最深层的 C5 开始。

先通过 $1\times1$ 卷积得到：

$
M_5=L_5(C_5)
$

其形状为：

$
M_5:[B,256,20,20]
$

然后将 M5 上采样 2 倍：

$
Up(M_5):[B,256,40,40]
$

为什么要上采样？

因为下一层 C4 的空间尺寸是 $40\times40$。只有把 M5 的空间尺寸调整到相同大小，才能与 C4 对应位置的特征进行融合。

接下来继续向浅层传播：

$
M_4=L_4(C_4)+Up(M_5)
$

得到：

$
M_4:[B,256,40,40]
$

再上采样：

$
Up(M_4):[B,256,80,80]
$

与 C3 对应的横向特征相加：

$
M_3=L_3(C_3)+Up(M_4)
$

得到：

$
M_3:[B,256,80,80]
$

最后继续：

$
M_2=L_2(C_2)+Up(M_3)
$

得到：

$
M_2:[B,256,160,160]
$

这样，深层语义信息就从 C5 一直传播到了 C2。

#### 3.3.4 为什么要进行横向融合？

这一步是 FPN 最重要的设计。

假设只进行上采样，不与浅层特征融合：

- M5 可以变成 $40\times40$、$80\times80$。
- 但它本质上仍然来自深层的低分辨率特征。
- 上采样只是增加空间尺寸，不会凭空恢复已经丢失的边缘、纹理和精细位置细节。

因此，FPN 需要把上采样后的深层特征，与 Backbone 中同分辨率的浅层特征融合。

两者分别提供：

| 特征来源 | 主要优势 |
|---|---|
| Top-down 深层特征 | 类别语义、上下文、较强的目标表达能力 |
| Lateral 浅层特征 | 边缘、纹理、局部结构、较精确的空间定位 |

通过融合，使高分辨率特征不再只是低层纹理，而是同时包含更强的语义信息。

这里可以把 FPN 理解为：

**把深层的语义信息逐级传递给浅层，让高分辨率特征也能够理解目标是什么。**

#### 3.3.5 第三步：3×3 卷积得到最终 P 特征

前面得到的是融合中间结果 M2、M3、M4、M5。

原始 FPN 会对每一级融合结果再使用一个 $3\times3$ 卷积，得到最终输出：

$
P_i=Conv_{3\times3}(M_i)
$

例如：

$
P_3=Conv_{3\times3}(M_3)
$

输入和输出形状均为：

$
[B,256,80,80]
$

这个卷积主要用于进一步处理融合后的特征，并缓解上采样可能带来的混叠等问题。

最终：

| 输出 | 特征尺寸 | 通道数 | 相对步长 |
|---|---:|---:|---:|
| P2 | $160\times160$ | 256 | 4 |
| P3 | $80\times80$ | 256 | 8 |
| P4 | $40\times40$ | 256 | 16 |
| P5 | $20\times20$ | 256 | 32 |

这样，FPN 就获得了一个多尺度特征金字塔。

原始论文中，各层使用统一的 256 通道，便于在不同尺度上使用共享的预测头。实际检测器可以采用其他通道数或不同的融合方式。

#### 3.3.6 FPN 为什么采用相加（Add），而不是拼接（Concat）？

这是理解原始 FPN 和 YOLO Neck 区别的关键。

原始 FPN 的融合操作是逐元素相加：

$
M_i=L_i(C_i)+Up(M_{i+1})
$

因此，两路特征必须具有相同的：

- Batch Size
- Channel
- Height
- Width

例如：

$
A:[B,256,40,40]
$

$
B:[B,256,40,40]
$

相加后：

$
A+B:[B,256,40,40]
$

通道数不会增加。

而 Concat 是沿通道维度拼接：

$
Concat(A,B):[B,512,40,40]
$

两种方式的区别：

| 操作 | 计算方式 | 输出通道 | 特点 |
|---|---|---:|---|
| Add | 对应位置逐元素相加 | 保持不变 | 计算和显存开销相对小，要求维度一致 |
| Concat | 沿通道维拼接 | 两路通道数之和 | 保留两路特征的独立通道，后续通常需要卷积融合 |

原始 FPN 选择 Add，是一种比较轻量的融合设计。

但要注意：**现在很多 YOLO 模型中的 FPN 路径使用的是 Upsample + Concat，并不是原始论文中的 Upsample + Add。**

### 3.4 PAN：Path Aggregation Network（路径聚合网络）

#### 3.4.1 为什么有了 FPN，还需要 PAN？

FPN 已经完成了从深层到浅层的信息传播：

$
P_5\rightarrow P_4\rightarrow P_3\rightarrow P_2
$

它解决了一个问题：

**让浅层高分辨率特征获得更强的语义信息。**

但还存在另一个方向的问题。

浅层特征中有大量细节和定位信息，而深层特征经过多次下采样，低层的精确定位信息需要经过较长的网络路径才能传到高层。

PANet 论文认为，这条路径过长，会增加低层定位信息传播到高层的难度。

因此，PANet 在 FPN 的基础上增加了一条自底向上的路径增强结构（Bottom-up Path Augmentation）。

它的目的可以理解为：

**把浅层中比较准确的定位信息，通过一条更短的路径重新传递到深层特征。**

PANet 最初由 Shu Liu 等人在 2018 年 CVPR 论文《Path Aggregation Network for Instance Segmentation》中提出。

#### 3.4.2 原始 PANet 的底向上路径

先回顾 FPN 的输出：

- P2：$160\times160$
- P3：$80\times80$
- P4：$40\times40$
- P5：$20\times20$

PANet 从 P2 开始：

$
N_2=P_2
$

然后对 N2 进行一次步长为 2 的 $3\times3$ 卷积：

$
Down(N_2):[B,256,80,80]
$

此时它与 P3 的尺寸相同，可以进行融合：

$
N_3=Conv_{3\times3}
\left(
Down(N_2)+P_3
\right)
$

得到：

$
N_3:[B,256,80,80]
$

接着继续向深层传播：

$
N_4=Conv_{3\times3}
\left(
Down(N_3)+P_4
\right)
$

$
N_5=Conv_{3\times3}
\left(
Down(N_4)+P_5
\right)
$

每一步都先下采样，再与 FPN 对应层融合。

整体流程：

~~~mermaid
flowchart TB
    P2["P2：256 × 160 × 160"] --> N2["N2 = P2"]
    N2 --> D3["3 × 3 Conv，Stride = 2"]
    D3 --> A3["与 P3 逐元素相加"]
    P3["P3：256 × 80 × 80"] --> A3
    A3 --> C3["3 × 3 Conv"]
    C3 --> N3["N3：256 × 80 × 80"]

    N3 --> D4["3 × 3 Conv，Stride = 2"]
    D4 --> A4["与 P4 逐元素相加"]
    P4["P4：256 × 40 × 40"] --> A4
    A4 --> C4["3 × 3 Conv"]
    C4 --> N4["N4：256 × 40 × 40"]

    N4 --> D5["3 × 3 Conv，Stride = 2"]
    D5 --> A5["与 P5 逐元素相加"]
    P5["P5：256 × 20 × 20"] --> A5
    A5 --> C5["3 × 3 Conv"]
    C5 --> N5["N5：256 × 20 × 20"]
~~~

原始 PANet 的这条路径仍然采用 Add，而不是 YOLO 中常见的 Concat。

#### 3.4.3 PAN 为什么能改善信息传递？

可以把两条路径放在一起看：

**FPN：**

$
P_5\rightarrow P_4\rightarrow P_3\rightarrow P_2
$

深层语义信息向高分辨率特征传播。

**PAN 的 Bottom-up Path Augmentation：**

$
N_2\rightarrow N_3\rightarrow N_4\rightarrow N_5
$

浅层定位信息向低分辨率特征传播。

两条路径互相补充：

| 路径 | 主要传递的信息 | 方向 |
|---|---|---|
| FPN Top-down | 深层语义信息 | 低分辨率 → 高分辨率 |
| PAN Bottom-up | 浅层定位信息 | 高分辨率 → 低分辨率 |

这样，深层特征不再只能依赖 Backbone 的长路径来获得浅层信息，而是可以通过 PAN 的额外路径更直接地融合定位信息。

#### 3.4.4 注意：原始 PANet 不只有这条底向上路径

这里需要特别区分两个概念：

**原始论文中的 PANet 是一套更完整的实例分割框架改进，不只是一个 YOLO Neck。**

论文主要包含：

1. Bottom-up Path Augmentation：底向上路径增强。
2. Adaptive Feature Pooling：自适应特征池化，让不同层级的特征都能够参与 Proposal 特征提取。
3. Complementary Branch：为 Mask Prediction 提供互补视角的分支。

其中，YOLO 等检测器中常说的 PAN，主要借鉴和采用的是第一部分的底向上路径聚合思想。

因此：

- 原始 PANet ≠ YOLO 中完整的 PAN Neck。
- YOLO 中的 PAN Neck 是针对检测器结构简化和改造后的特征融合路径。
- 不能看到模型中有一个 PAN，就认为它实现了原始 PANet 论文的所有模块。

### 3.5 为什么现在经常把 FPN 和 PAN 组合起来？

FPN 和 PAN 解决的是两个互补的问题：

- FPN：把强语义信息传递给高分辨率特征。
- PAN：把高分辨率特征中的定位信息重新传递给深层特征。

因此，很多检测器会采用：

$
\boxed{
Backbone\rightarrow FPN\rightarrow PAN\rightarrow Head
}
$

先进行自顶向下融合，再进行自底向上融合。

整体结构：

~~~mermaid
flowchart TB
    IMG["Input Image"] --> BB["Backbone"]
    BB --> B3["B3：Stride 8"]
    BB --> B4["B4：Stride 16"]
    BB --> B5["B5：Stride 32"]

    B5 --> U4["Upsample × 2"]
    U4 --> F4["Concat + Feature Block"]
    B4 --> F4
    F4 --> T4["Top-down P4"]

    T4 --> U3["Upsample × 2"]
    U3 --> F3["Concat + Feature Block"]
    B3 --> F3
    F3 --> T3["Top-down P3"]

    T3 --> D4["Downsample × 2"]
    D4 --> G4["Concat + Feature Block"]
    T4 --> G4
    G4 --> O4["Bottom-up P4"]

    O4 --> D5["Downsample × 2"]
    D5 --> G5["Concat + Feature Block"]
    B5 --> G5
    G5 --> O5["Bottom-up P5"]

    T3 --> H["Detect Head"]
    O4 --> H
    O5 --> H
    H --> OUT["P3 / P4 / P5 多尺度预测"]
~~~

这里画的是 YOLO 常见的 FPN + PAN Neck 结构示意图。

注意图中使用了 Concat + Feature Block，这是为了对应 YOLO 的实现；它与原始 FPN、PANet 的逐元素相加设计并不完全相同。

### 3.6 以 YOLO11 为例，逐层追踪 FPN + PAN 的特征维度

前面介绍的是原始 FPN 和 PANet 的结构。现在看实际检测模型如何使用这套思想。

以官方 YOLO11n 配置为例，输入：

$
X:[B,3,640,640]
$

YOLO11 Backbone 的关键输出为：

| 来源 | 特征层 | Shape |
|---|---|---|
| Backbone Layer 4 | B3 | $[B,128,80,80]$ |
| Backbone Layer 6 | B4 | $[B,128,40,40]$ |
| Backbone Layer 10 | B5 | $[B,256,20,20]$ |

这里使用的是 YOLO11n 的宽度缩放配置，所以通道数是 n 模型实际构建后的通道数。YOLO11s/m/l/x 会根据 YAML 中的 width、depth 和 max_channels 进行缩放，不能直接照搬这组通道数。

下面沿着 YOLO11 的 YAML Head 顺序走一遍。

#### 3.6.1 FPN：自顶向下融合

**第一步：B5 上采样，与 B4 拼接**

B5：

$
[B,256,20,20]
$

Nearest Neighbor Upsample × 2：

$
[B,256,40,40]
$

B4：

$
[B,128,40,40]
$

沿通道维度拼接：

$
Concat:
[B,256+128,40,40]
$

得到：

$
[B,384,40,40]
$

再通过 C3k2 模块融合：

$
T_4:[B,128,40,40]
$

**第二步：T4 上采样，与 B3 拼接**

T4：

$
[B,128,40,40]
$

上采样：

$
[B,128,80,80]
$

B3：

$
[B,128,80,80]
$

拼接：

$
[B,128+128,80,80]
$

得到：

$
[B,256,80,80]
$

再通过 C3k2：

$
T_3:[B,64,80,80]
$

至此，自顶向下的 FPN 路径完成。

#### 3.6.2 PAN：自底向上融合

现在从 T3 开始，向深层传播。

**第三步：T3 下采样，与 T4 拼接**

T3：

$
[B,64,80,80]
$

经过 $3\times3$、Stride=2 的 Conv：

$
[B,64,40,40]
$

与 T4 拼接：

$
[B,64+128,40,40]
$

得到：

$
[B,192,40,40]
$

再经过 C3k2：

$
N_4:[B,128,40,40]
$

**第四步：N4 下采样，与 Backbone 的 B5 拼接**

N4：

$
[B,128,40,40]
$

经过 Stride=2 Conv：

$
[B,128,20,20]
$

与原始 Backbone B5 拼接：

$
[B,128+256,20,20]
$

得到：

$
[B,384,20,20]
$

经过 C3k2：

$
N_5:[B,256,20,20]
$

#### 3.6.3 最终送入 Detect Head 的特征

YOLO11n 的三个输出为：

| Detect 输入 | Shape | Stride | 主要用途 |
|---|---|---:|---|
| T3 | $[B,64,80,80]$ | 8 | 小目标 |
| N4 | $[B,128,40,40]$ | 16 | 中等目标 |
| N5 | $[B,256,20,20]$ | 32 | 大目标 |

因此，整个 Neck 的关键数据流可以总结为：

~~~mermaid
flowchart TB
    B5["Backbone B5<br/>256 × 20 × 20"]
    B4["Backbone B4<br/>128 × 40 × 40"]
    B3["Backbone B3<br/>128 × 80 × 80"]

    B5 --> U4["Upsample"]
    U4 --> C4["Concat：384 × 40 × 40"]
    B4 --> C4
    C4 --> T4["C3k2<br/>T4：128 × 40 × 40"]

    T4 --> U3["Upsample"]
    U3 --> C3["Concat：256 × 80 × 80"]
    B3 --> C3
    C3 --> T3["C3k2<br/>T3：64 × 80 × 80"]

    T3 --> D4["Stride 2 Conv"]
    D4 --> P4C["Concat：192 × 40 × 40"]
    T4 --> P4C
    P4C --> N4["C3k2<br/>N4：128 × 40 × 40"]

    N4 --> D5["Stride 2 Conv"]
    D5 --> P5C["Concat：384 × 20 × 20"]
    B5 --> P5C
    P5C --> N5["C3k2<br/>N5：256 × 20 × 20"]

    T3 --> DET["Detect"]
    N4 --> DET
    N5 --> DET
~~~

这就是 YOLO11n 中 FPN + PAN 的主要特征融合路径。

注意：这里的 B3、B4、B5 是为了便于讲解而采用的符号，实际 YAML 中通过层索引引用 Backbone 的对应输出；T3、T4、N4、N5 是本文为了追踪特征流而使用的记号，并非 YAML 中真实的变量名。

### 3.7 原始 FPN、原始 PANet 与 YOLO 中的 FPN + PAN 有什么区别？

这三个概念很容易混在一起。

| 对比项 | 原始 FPN | 原始 PANet | YOLO 常见 FPN + PAN Neck |
|---|---|---|---|
| 代表论文 | CVPR 2017 | CVPR 2018 | 不对应单独一篇同名论文 |
| 核心设计 | Top-down + Lateral | FPN + Bottom-up Path Augmentation 等 | Top-down + Bottom-up |
| 信息流 | 深层 → 浅层 | 深层语义与浅层定位双向增强 | 深层 → 浅层 → 深层 |
| 主要融合操作 | Add | Bottom-up 路径主要使用 Add | 常用 Concat |
| 融合后模块 | 1×1、3×3 Conv | 3×3 Conv 等 | C3、C2f、C3k2 等 |
| 主要目的 | 各尺度获得强语义特征 | 缩短低层定位信息到高层的路径 | 融合多尺度语义和定位信息，供检测头使用 |

这里还要注意：PANet 原始论文不只是增加一条反向路径，还包含 Adaptive Feature Pooling 和用于实例分割的 Complementary Branch。YOLO Neck 通常只借鉴了其中的路径聚合思想。

### 3.8 YOLOv3、YOLOv5、YOLOv8、YOLO11 中的变化

FPN 和 PAN 的思想并不是每一代 YOLO 都完全相同。

以 Ultralytics 的典型检测结构为例：

| 模型 | Neck 结构特点 | 融合模块 |
|---|---|---|
| YOLOv3 | 主要使用自顶向下 FPN | Upsample、Concat、卷积 |
| YOLOv5 | 增加自底向上的 PAN 路径 | C3 |
| YOLOv8 | 保留 FPN + PAN 路径 | C2f |
| YOLO11 | 保留 FPN + PAN 路径 | C3k2 |

YOLOv5 的典型 Neck 已经采用了：

1. P5 上采样，与 Backbone P4 拼接。
2. 再上采样，与 Backbone P3 拼接。
3. P3 下采样，与中间 P4 特征拼接。
4. 再下采样，与 Backbone P5 特征拼接。

YOLOv8、YOLO11 的整体路径也类似，但每个融合位置使用的特征处理模块不同。

因此，**FPN + PAN 描述的是特征信息如何在不同尺度之间流动，而 C3、C2f、C3k2 描述的是融合后如何进一步处理特征。** 两者属于不同层面的设计。

可直接查看官方配置：

- [YOLOv5s.yaml](https://github.com/ultralytics/yolov5/blob/master/models/yolov5s.yaml)
- [YOLOv8.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml)
- [YOLO11.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml)

### 3.9 FPN + PAN 为什么对小目标检测有帮助？它能解决所有小目标问题吗？

结合前面的结构，可以理解它为什么对小目标有帮助。

假设输入图片中有一株很小的植物：

- Backbone 的浅层特征保留了较多叶片边缘和纹理。
- FPN 将深层语义信息传递到较高分辨率特征。
- PAN 再将高分辨率特征中的定位信息向较深层传递。
- Detect Head 可以在不同尺度的特征图上进行预测。

这使得模型不必只依赖最深层、最粗糙的特征来检测小目标。

但是，**FPN + PAN 并不能凭空恢复 Backbone 已经丢失的图像细节。**

例如输入为 $640\times640$：

- P3/8 是 $80\times80$。
- P4/16 是 $40\times40$。
- P5/32 是 $20\times20$。
- 如果增加 P2/4，则是 $160\times160$。

P2 的空间分辨率更高，理论上能够保留更细的空间信息，但它也会带来更大的显存和计算开销。

以相同通道数为例：

$
\frac{160\times160}{80\times80}=4
$

P2 的空间位置数量是 P3 的 4 倍。

所以增加 P2 检测头并不一定提升最终 AP，还需要考虑：

- Backbone 是否保留了足够有用的浅层特征。
- Neck 是否能够有效融合这些特征。
- 检测头是否具备足够的表达能力。
- 正负样本分配策略是否适合小目标。
- 训练数据中小目标的标注质量和数量。
- 背景纹理是否会造成大量干扰。

对于只有 5–10 px 的植物目标，FPN + PAN 可以帮助融合语义和定位信息，但它不能单独保证每株植物都被检测出来。输入分辨率、下采样倍率、浅层特征质量、标签分配和训练数据都需要一起考虑。

### 3.10 FPN + PAN 是 CNN 中通用且必须的设计吗？

不是。

它是一种非常有效的多尺度特征融合设计，但不是所有视觉模型都必须使用。

不同模型可以采用不同方案：

| 结构 | 核心思路 |
|---|---|
| FPN | 自顶向下 + 横向连接 |
| PAN / PANet 路径增强 | 增加自底向上的特征传播 |
| BiFPN | 对双向多尺度融合进行重复堆叠，并使用可学习的加权融合 |
| NAS-FPN | 使用神经架构搜索寻找特征金字塔连接结构 |
| HRNet | 在网络不同阶段持续保持多分辨率分支，并反复交换信息 |
| Transformer 多尺度 Encoder | 通过注意力机制在不同尺度之间交互特征 |

例如，原始 DETR 使用 CNN Backbone 输出的单尺度特征，再展平后输入 Transformer Encoder，并没有采用 YOLO 这种典型的 FPN + PAN Neck。

Deformable DETR、RT-DETR 等模型则可以采用多尺度特征输入和不同形式的特征融合机制。

因此，FPN + PAN 不是 CNN 的固定规则，而是一种针对多尺度视觉任务非常成熟的工程设计。

### 3.11 本节小结

可以把这三个结构的关系记成：

- **Backbone**：从图片中提取不同分辨率、不同语义层次的特征。
- **FPN**：将深层语义信息传递到高分辨率特征。
- **PAN**：将浅层定位信息通过额外路径传递到深层特征。
- **Neck**：负责多尺度特征融合，FPN + PAN 是其中一种常见实现。
- **Head**：接收融合后的 P3、P4、P5 等特征，完成分类和边界框预测。

最重要的是理解信息流：

$
\boxed{
FPN:\ Deep\rightarrow Shallow
}
$

$
\boxed{
PAN:\ Shallow\rightarrow Deep
}
$

两者结合，使不同尺度的特征能够同时利用高层语义信息和低层定位信息。

---

## 4. NMS 与匈牙利算法的区别

两个算法都涉及多个候选对象，但解决的问题完全不同。

| 对比项 | NMS | 匈牙利算法 |
|---|---|---|
| 核心目的 | 删除重复检测 | 寻找两个集合之间的最优一对一匹配 |
| 输入 | 候选框、置信度、类别（按实现需要） | 成本矩阵 |
| 核心依据 | IoU 和置信度 | 匹配成本及全局分配约束 |
| 输出 | 被保留的候选框子集 | 两组对象之间的匹配索引 |
| 算法特点 | 贪心式抑制 | 全局最优指派 |
| 是否需要 GT | 不需要 | 算法本身不需要；DETR 使用 GT 构造匹配 |
| 常见应用阶段 | 传统检测器推理后处理 | DETR 训练匹配、多目标跟踪数据关联 |

可以用一句话区分：

- **NMS：一组候选框中，哪些框应该留下？**
- **匈牙利算法：左边这一组对象，应该分别与右边哪一个对象匹配？**

它们并不是互相替代的算法。

---

## 参考资料

### FPN + PAN

11. [Lin et al., Feature Pyramid Networks for Object Detection, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_for_Object_Detection_CVPR_2017_paper.html)
12. [Liu et al., Path Aggregation Network for Instance Segmentation, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Path_Aggregation_Network_for_Instance_Segmentation_CVPR_2018_paper.html)
13. [Ultralytics：YOLO 架构详解](https://docs.ultralytics.com/zh/guides/yolo-architecture/)
14. [Ultralytics YOLOv5s 官方配置](https://github.com/ultralytics/yolov5/blob/master/models/yolov5s.yaml)
15. [Ultralytics YOLOv8 官方配置](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml)
16. [Ultralytics YOLO11 官方配置](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml)

### NMS

1. [Torchvision：torchvision.ops.nms 官方文档](https://docs.pytorch.org/vision/main/generated/torchvision.ops.nms.html)
2. [Ultralytics：NMS 官方实现](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/nms.py)
3. [Ultralytics：YOLO26 End-to-End NMS-Free Detection](https://docs.ultralytics.com/guides/end2end-detection)
4. [Hosang et al., Learning Non-Maximum Suppression, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Hosang_Learning_Non-Maximum_Suppression_CVPR_2017_paper.pdf)

### 匈牙利算法

5. [H. W. Kuhn, The Hungarian Method for the Assignment Problem, 1955](https://doi.org/10.1002/nav.3800020109)
6. [James Munkres, Algorithms for the Assignment and Transportation Problems, 1957](https://doi.org/10.1137/0105003)
7. [SciPy：linear_sum_assignment 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
8. [DETR 官方源码：models/matcher.py](https://github.com/facebookresearch/detr/blob/main/models/matcher.py)
9. [DETR 官方论文：End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872)
10. [Bewley et al., Simple Online and Realtime Tracking, 2016](https://arxiv.org/abs/1602.00763)
