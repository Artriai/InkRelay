# InkRelay · 全幅训练标签适配器

这是 InkRelay 的私人实测补充件。将已通过原生逐像素核对的 2D T2 标注按官方布局写为 **65 层 ZYX Zarr**。只在第 32 层存已有标注，其余层利用标准 Zarr 零填充值，不写实体数据。墨迹和原有验证掩码的 **1,045 个压缩块**逐字节复制；监督掩码按照各卷的训练/验证角色重新组合。没有训练模型，没有读出新字，没有投稿或对外公开。

| 卷 | 居中标签数组形状（每个角色） | 三层标注实际存储 |
|---|---|---:|
| PHerc1667，训练侧 | 65 × 38,182 × 31,587 | 562,987 字节 |
| PHerc0841，整卷验证 | 65 × 14,655 × 19,098 | 1,489,089 字节 |

两个实际目录合计 **2,052,076 字节**，对应逻辑上 289,757,524,680 个 uint8 槽。逻辑槽绝大多数本来就该是隐式零，不是压缩了 289 GB 实际 CT 数据。独立程序检查过全部显式块、填充值和监督交并操作。

本次不是仅测试裁剪后从零坐标开始的图像。固定 12 月版本的原生 C++ 读取器在两张真实全幅的原始坐标（例如 1667_0 的 Y=19,200、X=19,456）直接读了 **4 个训练补丁和 5 个整卷隔离的验证补丁**，所有 CT 与标签逐像素一致。读取测试只把这 9 个已验证的真实 CT 窗口放入稀疏全尺寸影像存储用于核对坐标，**没有全量下载 CT，也没有在缺失 CT 的位置自动找补丁**。另做了 22 次真实深度窗口检查：4 个训练补丁各测试 −1/0/+1 层；5 个验证补丁各用两个本会触发前后偏移的种子，验证模式仍正确固定居中。对应 CT 与监督层逐像素一致。

验证卷的有效监督为「可信监督 ∩ 原有验证」；训练卷为「可信监督 − 原有验证」。实际验证的每个训练补丁也都不碰任何原有验证像素。任何未知像素不充当负样本。全幅数组可与拥有相同 T2 渲染坐标且完整的真实 CT 存储配合使用；真正训练时仍须保持整卷隔离，并为要跑的补丁校验 CT 是否真实存在。不要让训练器自动发现本测试里未填 CT 的位置。

## 复验

需要先前的私有 `InkRelay-Native-Transfer-Addendum`（用它的依赖、编译好的官方 CPU 读取器、0841_0 已验证输出）、`InkRelay-Native-Fast-Path`（1667_0 输出及新标签补丁证明）和 `InkRelay-T2-Field-Pack`（真实 CT 窗口）。用复制方式把两个前者 `evidence/zarr/<key>` 中的 1667_0、0841_0 放在同一 `source-labels` 根目录；整个官方数据集不必下载。

```bash
sha256sum -c SHA256SUMS.txt
python verify_full_native_layout.py --origin source-labels --converted labels

A=../InkRelay-Native-Transfer-Addendum
export LD_LIBRARY_PATH="$A/native-prereq/debian/root/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="$A/native-prereq/native-install"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python full_canvas_native_labels.py --upstream "$A/native-prereq/villa-subset" \
  --exports source-labels --field-pack ../InkRelay-T2-Field-Pack \
  --bridge ../InkRelay-Native-Fast-Path/evidence/native-mask-bridge \
  --out placement-test
```

生产辅助函数 `lift(src_dir, output_segment_dir, segment_name, validation=True|False)` 单次写入一个新段，不改写原 Zarr，以原版本物理坐标产出新标签。适用格式为 `uint8`、二元 0/255、单 512×512 Zarr v2、带明确继承验证图层；如果轴序、填充值、压缩或块布局不同，会拒绝而非猜测。当前运算不支持为训练与验证创建同卷重叠的布局。

数据：[Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data)，输入和贡献人沿用前包原始来源说明。这里的标签是原标注重投影、监督遮罩与 Zarr 结构变换的衍生品，适用 CC BY-NC 4.0；自写代码 MIT。固定的官方代码版本为 [3f7e0de539003b2391d99851cb9a84391cb2dbb9](https://github.com/ScrollPrize/villa/tree/3f7e0de539003b2391d99851cb9a84391cb2dbb9)。AI 辅助了代码与文案，证据为实际运行结果。

