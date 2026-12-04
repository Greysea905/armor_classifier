# armor_classifier — 小装甲板三分类训练

对应推理项目 `/home/niki/Greysea/RMV27/autoaim-armor-27`。
当前三类 `3`、`4`、`sentry` 全部为小板。协议为 **armor-gray-letterbox64-v1**，裁剪版本为 `v2-small-only-26x32`。

| 输出索引 | 标签 | 通信 target_id |
|---|---|---|
| 0 | 3 | 3 |
| 1 | 4 | 4 |
| 2 | sentry | 7 |

已在 AutoDL 完成本协议重训及 ONNX 导出：最佳 PT 权重在369张验证图上准确率100%，60张同张量 PT/ONNX 概率对照通过。完整 ONNX 验证和实车效果仍待确认。旧的默认随机裁剪/中心裁剪权重与本协议不同，部署时使用本次 `armor_small_letterbox64` 运行的新权重。

## 最近一次正式训练结果

以下结果来自2026-12-04回传的 AutoDL 训练日志，不是本机临时小样本测试。

| 项目 | 结果 |
|---|---|
| 环境 | Ultralytics 8.4.160、Python 3.12.3、PyTorch 2.3.0+cu121、RTX 3080 Ti |
| 数据 | 训练1949张、验证369张，3类 |
| 训练轮数 | 计划50轮，第16轮正常早停，patience=15 |
| 最佳验证轮次 | 第1轮；之后15轮验证指标未提高 |
| 最佳 PT 验证 Top-1 | 100%；重载后的自定义 Validator 验证同为100% |
| ONNX | 导出成功，opset17，约5.9 MB，float32，固定batch=1 |
| PT/ONNX 概率对照 | 60张，最大绝对误差 `4.82032191939652e-10`，类别不一致0张 |
| 对照阈值 | 绝对误差不超过 `1e-4` 且类别一致；本次通过 |

正式产物位于 AutoDL：

```text
/root/autodl-tmp/armor_letterbox_retrain/armor_classifier/runs/armor_small_letterbox64/weights/
```

第1轮达到100%后，训练损失继续下降但验证准确率不能进一步提高，因此触发早停；无需仅为跑满50轮而重训。三分类的 Top-5 不具区分意义。`half` 弃用提示和图片读取速度提示没有阻止本次导出或验证。

60张导出对照证明这些样本的 PT/ONNX 输出一致，不替代全部369张 ONNX 验证，也不代表新场景泛化。验证片段仍来自训练视频，最终还需独立视频和实际 C++ 链路验证。

## 训练与部署必须一致的预处理

所有尺寸均为宽×高。`src/classifier_preprocess.py` 和 `src/classifier_training.py` 原样复制自上述推理项目的 `tools/`，本项目可以独立上传 AutoDL，不依赖本机绝对路径。来源及文件哈希记录在 `config/preprocess_source.json`。

| 步骤 | 固定约定 |
|---|---|
| 四角点 | 灯条中心线端点，左上、右上、右下、左下 |
| 透视展开 | 小板 32×32，灯条映射到 y=9、21；INTER_LINEAR，越界补黑 |
| ROI | 左右各裁 3 列，上下不裁；COLOR_BGR2GRAY；uint8，26×32 |
| Letterbox | 长边缩放到64，允许放大；OpenCV INTER_LINEAR_EXACT |
| 缩放尺寸 | 26×32 → 52×64 |
| 补边 | 左右各6列黑边，上下不补，输出64×64；无后续裁剪 |
| 张量 | 灰度复制为三个相同通道；float32，乘1/255一次；CHW/NCHW |
| 其他处理 | 无二值化、CLAHE、逐图标准化或 ImageNet mean/std |

通用取整规则（避免 Python `round()` 的银行家舍入）：

```python
L = max(w, h)
new_w = max(1, (w * 64 + L // 2) // L)
new_h = max(1, (h * 64 + L // 2) // L)
left = (64 - new_w) // 2
top = (64 - new_h) // 2
# 剩余补边放右/下；值为0
```

图像加载后的训练、训练中验证、最佳权重验证、独立 PT/ONNX 验证均使用 `GrayscaleLetterbox64`。它完整替换 Ultralytics 默认 transform，不执行 RandomResizedCrop、CenterCrop、翻转、RandAugment、随机擦除或颜色增强。不要在它后面再次调用 ToTensor/Normalize/resize。本次是无随机增强的对齐基线，后续增强应在原始灰度 ROI 上执行且不能裁掉笔画。

`data/`、`datasets/` 保存原始26×32灰度ROI，**不预先保存64×64图**。训练前会检查全部图片，适配器也会拒绝40×32宽图、旧高度24图、彩色图、64×64图和错误数据类型。

## 数据生成与划分

```bash
python src/build_dataset.py --all --step 7 --replace
python src/split.py --src data --ratio 0.85 --gap-seconds 0.5 --max-val-ratio 0.2 --replace
```

- `video/3`、`video/4`、`video/sentry` 共7段视频，每7帧抽取一次。
- 分类裁剪固定 `size=0`，不再按灯条间距推测大小。此前误走大板分支的113张（3号31、4号64、sentry 18）已从原视频重新透视提取；以后修复类似数据也不能直接缩放宽图。
- 默认使用原有数据生成检测模型 `../rmv_autoaim_lxy/detect/models/armor_detector.onnx`，可通过 `--model` 指定路径。改变检测器可能改变有效样本与角点分布；此次保留检测器，仅统一分类裁剪和预处理。
- 来源帧号、FPS、小板标记及裁剪版本记录在 `data/manifest.json`。
- 每视频拿约15%有效样本的连续片段用于验证，前后0.5秒隔离帧仅保留在data，不复制到datasets。每段视频隔离后的验证占比最多20%。详细划分见 `datasets/split_manifest.json`。
- `--replace` 会先完成新输出再备份并替换，旧数据保存在 `backups/`。上传请使用新目录，不要把新旧datasets合并。

时间隔离不能保证同一视频较远时间的静止画面不相似；泛化结论需要独立拍摄视频。

## 数据统计与本机一致性检查

已从视频按小板几何重新提取全部2462张。此前113张宽图已修正（3号31、4号64、sentry 18）；其余2349张与旧小板图逐字节相同。旧data/datasets保存在backups中。

| 类别 | 训练 | 验证 | 隔离 | 总计 |
|---|---:|---:|---:|---:|
| 3 | 423 | 82 | 41 | 546 |
| 4 | 666 | 124 | 39 | 829 |
| sentry | 860 | 163 | 64 | 1087 |
| 合计 | 1949 | 369 | 144 | 2462 |

验证占保留样本的15.92%；原来的逐图切分归属未改变，最短时间隔离大于0.5秒，训练/验证无像素完全相同图。30张真实ROI与实际推理项目C++预处理逐像素一致，本机张量最大误差0；报告见 `review/dataset_audit.json`。

`review/small_letterbox_comparison.png` 每类三排依次为旧错误宽图、原视频重新提取的小板图、最终Letterbox64输入。11项单元/集成测试通过；临时小样本1轮随机初始化训练已验证checkpoint重载、PT/ONNX独立验证、固定接口导出和同张量概率对照。后者仅验证流程，不是正式训练或准确率评估，记录见 `review/training_smoke.json`。

## AutoDL 重训

上传最新版 `armor_classifier_autodl.tar.gz`，在新的目录解压，避免旧的宽图或缓存混入。

```bash
mkdir -p armor_letterbox_retrain
tar -xzf armor_classifier_autodl.tar.gz -C armor_letterbox_retrain
cd armor_letterbox_retrain/armor_classifier
python -m pip install -r requirements.txt
python src/train.py --device 0
```

固定 Ultralytics 8.4.160，使用带 CUDA 的 PyTorch 镜像。首次下载 `yolo11n-cls.pt` 需要联网，也可手动将此预训练文件放到运行目录。默认50轮、patience15、batch128，显存不足用 `--batch 64`。默认从通用分类预训练权重开始，不 resume 旧中心裁剪训练。

训练脚本会检查数据，调用自定义 Trainer；训练完成后重载实际运行目录中的best.pt，再用自定义 Validator 验证，导出固定batch=1、float32、非动态ONNX（不依赖onnxslim），最后以同一批Letterbox张量比较PT和ONNX的概率。默认抽查每类最多20张验证图，绝对误差阈值1e-4，类别预测必须一致；失败会报错。

第一次运行输出目录通常是 `runs/armor_small_letterbox64/weights/`（重复运行自动加后缀）：

- `best.pt`、`last.pt`：checkpoint。
- `best.onnx`：float32 `[1,3,64,64]` → `[1,3]`，输出Softmax概率。
- `classes.json`：类别与通信编号。
- `preprocess.json`：预处理协议与全小板约束。
- `export_parity.json`：同张量PT/ONNX误差与类别一致性结果。

Letterbox和归一化在模型外执行，ONNX不包含这些操作。加载checkpoint、验证和导出时必须保留 `src/classifier_preprocess.py`、`src/classifier_training.py`，从本项目脚本执行可自动导入。

## 独立验证（必须使用本项目入口）

```bash
python src/validate.py --model runs/armor_small_letterbox64/weights/best.pt --device 0
python src/validate.py --model runs/armor_small_letterbox64/weights/best.onnx --device cpu
python src/compare_exports.py \
  --pt runs/armor_small_letterbox64/weights/best.pt \
  --onnx runs/armor_small_letterbox64/weights/best.onnx
```

**不要直接执行普通 `yolo val ...` 或不指定适配器的 `model.val()`**，否则可能回到默认中心裁剪，尤其ONNX不保存Python transform。普通 `yolo predict` 也不能用于证明这套协议一致；直接调用 `classifier_preprocess.preprocess(gray)[None]` 构造输入张量，再送入ONNX Runtime。

## 下载与部署

下一步先使用上面的 `src/validate.py` 对新 ONNX 完成全部369张验证，记录准确率；目前回传日志只包含完整 PT 验证和60张 PT/ONNX 对照。

从本次正式运行的 `weights/` 下载以下文件：

```text
best.onnx
best.pt
classes.json
preprocess.json
export_parity.json
```

检查标签顺序为 `["3", "4", "sentry"]`、通信编号为 `[3, 4, 7]`，预处理协议为 `armor-gray-letterbox64-v1` 且全部小板。通过独立视频验证后，备份推理项目原模型，将新 `best.onnx` 复制到 `autoaim-armor-27/detect/models/armor_classifier.onnx`；其他文件留档。

推理侧必须继续使用全小板 v2 裁剪、Letterbox64 和一次 `1/255` 归一化。不能只替换模型后恢复直接拉伸或中心裁剪。替换后还需测试实际 C++ 推理、置信度和实车多车表现；本对话尚无这些结果，不能把当前验证集100%写成实车准确率。

## Git 与本地生成文件

版本控制保留 `src/`、`config/`、`tests/`、`requirements.txt` 和本说明，包括适配器及协议来源记录。以下内容由 `.gitignore` 排除：

- 原始视频、裁图、切分数据、旧数据备份及生成中的临时目录。
- `runs/` 中的权重、图表、验证结果和导出报告，以及单独存放的模型文件。
- `review/` 中的本地对比图和检查报告。
- AutoDL 上传压缩包及对应 `.sha256` 校验文件。
- Python 字节码、虚拟环境、测试/检查缓存、日志和编辑器临时文件。

数据与权重不会随 `git clone` 下载，需要单独传输；AutoDL 上传包也属于本地生成产物。被忽略的文件不会因此删除，已跟踪文件也不会自动退出版本控制。

## 测试

```bash
python -m unittest discover -s tests -v
# 本机可运行跨语言对照；AutoDL无该二进制时此项跳过
ARMOR_CPP_TEST=/home/niki/Greysea/RMV27/autoaim-armor-27/build/test_classifier \
  python -m unittest discover -s tests -v
```

覆盖小板裁剪、拒绝宽图、全图内容与补边、C++/Python像素/浮点张量对照，以及实际Ultralytics训练、训练中验证、独立验证三条数据加载路径和时间段切分约束。使用同一OpenCV算法后仍以实测对照为准。
