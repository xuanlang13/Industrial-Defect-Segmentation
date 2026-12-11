# 工业零件表面缺陷检测与分割

[English](README.md)

## 项目简介

基于 PyTorch 的工业零件表面缺陷检测与分割原型。最终模型采用 ImageNet 预训练的 ResNet-18 编码器与 U-Net 解码器。仓库保留独立推理 CLI、训练代码与冻结评价流程。

## 功能

支持单图与目录批量推理，可递归扫描子目录。逐图输出 OK/NG、原尺寸二值掩码和缺陷叠加图，可选热力图，并提供 CSV 和产物审计。批量任务会记录损坏图片并继续处理其余输入。

## 模型结构

图像转换为 RGB，经等比例缩放与填充至高 640、宽 256，模型内部执行 ImageNet 归一化。RGB 版本沿用受控对比的模型结构，以中性辅助通道替代 CLAHE 信息。阈值冻结为 0.20，模型网格中任一像素达阈值即判为 NG，判定包含填充区；输出掩码还原至原图尺寸。

## 数据集

使用 [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)。官方测试集 1,004 张，其中缺陷图 110 张、正常图 894 张。数据集采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，请从 ViCoS 获取数据。

## 实验结果

以下结果来自独立官方测试集。两组模型使用 0.20 阈值，测试集未用于阈值选择。

| 指标 | 轻量 U-Net | ResNet-18 U-Net（RGB，种子 456） |
| --- | ---: | ---: |
| 缺陷召回率 | 70.00% | 84.55% |
| 缺陷漏检率 | 30.00% | 15.45% |
| 正常图误检率 | 0.00% | 0.45% |
| Global Dice | 0.6090 | 0.8100 |
| Global IoU | 0.4378 | 0.6807 |

最终模型 TP=93、FN=17、FP=4、TN=890，召回率提升 14.55 个百分点。Dice/IoU 基于填充后的模型网格全量汇总。见[实验口径](docs/experiment-provenance.md)及[本地真实结果对比示例](examples/README.md)。

## 安装

已验证环境为 Python 3.9.25、PyTorch 2.1.0、TorchVision 0.16.0、NumPy 1.26.4、OpenCV 4.10.0。请参考 [PyTorch 官方版本矩阵](https://pytorch.org/get-started/previous-versions/#v210)。

```sh
# CPU 环境将轮子索引的 cu118 改为 cpu。
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## 快速开始

将已获授权的原版冻结权重置于 `models/r18_rgb_seed456.pt`，SHA-256 为 `c0f6257ca30a5dd165a294096c1f64f06a619e87323749a359e66b4d83eed0f5`。执行：

```sh
python verify_release.py
```

仓库和 Release 不附带权重。见[权重说明](models/README.md)及[训练和评价流程](research/README.md)。

## 单图推理

```sh
python run_detector.py --input KolektorSDD2/test/20042.png --output outputs/single --deep-audit
```

## 批量推理

```sh
python run_detector.py --input KolektorSDD2/test --output outputs/batch --recursive --heatmap --deep-audit
```

可用时默认使用 CUDA，`--cpu` 强制使用 CPU。重复运行会生成独立输出目录。此处命令用于推理，正式指标由研究目录中的评价脚本计算。

## 输出格式

`predictions.csv` 记录状态、OK/NG、最高概率、像素数、耗时和产物路径。`masks/` 和 `overlays/` 保存 PNG，`heatmaps/` 为可选产物。`run_info.json` 记录模型哈希、阈值及审计结果。存在过滤项时生成 `skipped_files.csv`。批量任务遇到损坏图片会继续处理其余输入，最终以退出码 2 报告部分失败。

## 性能测试

历史测试使用 RTX 4060 Laptop GPU，从训练集选择 100 张图像，预热 5 次，逐张推理并保存掩码及叠加图，不保存热力图。端到端平均 **24.805 ms/张**，P95 **28.195 ms/张**，吞吐量 **40.151 张/秒**，PyTorch 峰值显存分配 **178.14 MB**（沿用报告单位）。计时不含加载模型和相机采集。历史工程可靠性验收 **21/21 PASS**。

## 局限

该项目为科研与作品展示原型，结果基于单一数据集。当前阈值在测试集中漏检 17 张缺陷图像。若阳性像素仅在填充区，图像可判为 NG 而还原掩码为空，CSV 会标记此类情况。实际产线应用需在目标零件与成像条件下验证。

## 许可与致谢

项目源码许可待确认代码权属后确定。仓库未分发数据集、衍生样例图或训练权重。依赖按各自上游许可单独安装，见[第三方说明](docs/third-party.md)。

感谢 Kolektor Group d.o.o. 与 ViCoS Lab 提供数据。引用：Jakob Božič、Domen Tabernik、Danijel Skočaj，*Mixed supervision for surface-defect detection: from weakly to fully supervised learning*，Computers in Industry，2021。
