# 六麦克风阵列与单通道 CRN 的离线去噪对照

同一固定房间仿真中比较空间滤波与单通道学习式去噪。最快体验是用 Python 复算 30 句冻结表，再看[七轨声谱图](figures/spectrograms.png)。有本地授权输入时可复跑单条验证语音。

## A · 先检查证据

解压后在含本 README 的目录运行。Python 3.13.9，前两条只依赖标准库和随附 data，第三条需 NumPy 和 Matplotlib。每次复算写入 build，保留 results 原件。

```powershell
python -B scripts/audit.py
python -B tests/test_audit.py
python -B scripts/charts.py
```

应见 180 行、30 个配对 ID、6 方法及 6 项测试通过。数据校验检查重复、缺行、场景、活动点、有限值和同句差值。哈希不符时恢复原版 data。按 SNR 和目标 RT60 查看 [metrics.csv](results/metrics.csv)，全频与带限均列出平均值、中位数、样本标准差及正负计数。无无效行，负值全部保留。

| 内部 test 方法 | 全频均值 | 中位数 | 样本 SD | 负增益 | 带限均值 |
|---|---:|---:|---:|---:|---:|
| M3 | +0.00000 | +0.000 | 0.000 | 0/30 | +0.000 |
| DAS_Oracle_DOA | +0.49768 | +0.532 | 0.388 | 4/30 | +1.291 |
| GCC_DAS | -0.25323 | -0.004 | 0.847 | 16/30 | -0.177 |
| MVDR_Oracle_DOA_Practical | +0.52842 | +0.836 | 1.151 | 6/30 | +2.265 |
| GCC_Practical_MVDR | -2.54130 | -0.442 | 3.747 | 23/30 | -3.077 |
| CRN | +6.14138 | +6.355 | 1.964 | 0/30 | +5.022 |

单位为 dB。每句以 M3 target_image 为参考，先取共同活动点、不另去均值、保护项 1e-12。SI-SDRi 为输出 SI-SDR 减同句 M3 SI-SDR。带限历史值先对整段做六阶 Butterworth 300–6800 Hz 双向滤波，再选活动点。本次复算使用历史带限增益列。只覆盖 4 位测试说话人，不能据此推断真实房间效果。

![阵列与方向配对](figures/geometry_pairs.png)

左图为真实房间坐标，阵列孔径仅 0.125 m。右图每点一条语句，纵轴为已知方向减估计方向。实用协方差保持一致，均差 +3.06972 dB，0.2 s 组 +7.82 dB。强干扰能给出很稳定的错误方向。[逐句配对](results/direction_pairs.csv) · [分组](results/direction_summary.csv)

## B · 单条真实验证实验

原机沿用继承 Anaconda 的 Python 3.13.9、PyTorch 2.9.1+cu126 和 RTX 3060 12 GiB。新环境建议在独立 venv 内用 python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.txt 安装，未验证全新安装。auto 支持 CPU 回退，本次只实测 CUDA。

需持有原项目授权文件，清单与原始摘要见 [inputs.json](configs/inputs.json)。将下例 ../../.. 换成包含各章目录的根路径。本机试验布局为项目根下 Chapter9_Code/private/trial。prepare 仅从该目录读取核准的 23 个文件，含一条 val NPZ、必要算法源码、校验清单与模型。local 仅创建一次，已准备好可从第二条开始。若有 SHA256 错误，检查原文件版本和换行，勿修改冻结记录。任意新录音不符合本次固定输入契约。

```powershell
python -B scripts/prepare.py --source ../../..
python -B scripts/validate_config.py --config configs/pipeline.yaml
python -B scripts/run_pipeline.py --config configs/pipeline.yaml --mode repeatability
python -B scripts/beam.py
```

repeatability 已自动执行两遍。查看 outputs 中两个运行目录的 stage_log.jsonl 和 comparison 文件，要求七阶段成功、状态与方向一致、最大波形误差不高于 1e-5。若方向无效，跳过两条 GCC 波束，查 failure_reason。生成的 local、outputs 含私有信息，切勿发布。

![分支](figures/architecture.png)

16 kHz 六麦线阵，间距 0.025 m，保留公共延迟 40 点，不分通道归一化。阵列分支从 mixture 估角，保留 0° 已知方向诊断。DAS 等权对齐，MVDR 取带内最低能量 20% 混合帧估计协方差，不足 20 帧退回全帧并记录，加载比例 0.1，带外直通 M3。独立 CRN 只用 mixture[:,2]，四层卷积编码、BiLSTM、跳连解码预测标准化目标对数幅度，复用输入相位。第 38 轮，3,138,993 参数。居中分帧与双向上下文限定为离线。标签只用于契约检查和事后参考，掩码只用于评分。

![已知角度验证波束](figures/beam.png)

第五章原图取 mvp_0008 的 1 和 3 kHz，0° 单位响应。Oracle 协方差曲线额外使用噪声真值，仅供分析。主流程只用实用协方差。beam.py 从同一 val 数据复绘，不做模型推理。

[试听说明](demos/README.md) · [验收记录](docs/checks.md) · [数据及许可](LICENSE_STATUS.md)

## C · 历史流程，仅供阅读

本章没有执行以下历史生产命令。仅适用于单独备份的原项目，各章分别从其根目录执行，原脚本可能覆盖数据和权重。第三章 python src/data/dataset_generator.py --config configs/dataset_config.yaml --mode mvp --out data/processed 依赖第二章 RIR 和 dev-clean。第四、五章提供方向与波束基线。第六章依次为 python scripts/compute_stats.py、python scripts/train.py full、python scripts/freeze.py、python scripts/evaluate.py。按验证集损失选模后冻结，第七章按 ID 汇总。不要在验收原件上重跑。
