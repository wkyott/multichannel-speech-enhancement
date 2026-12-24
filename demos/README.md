# 试听顺序
使用本地授权运行目录 listening 下的同增益 PCM16，先听 M3_reference、CRN_M3、target_image_M3，再比较两种方向的 DAS 和 MVDR。float 为评分原件。文件映射、长度和峰值见 [metadata](audio_metadata.json)。均为 mvp_0008，val，目标 RT60 0.2 秒，阵列 SNR −5 dB，7 轨均可用。GCC 48.265° 靠近 50° 干扰，0° 是已知目标。只用于工程演示。[单句 CSV](pipeline_metrics.csv)
![统一幅度](../figures/waveforms.png)
![统一色标](../figures/spectrograms.png)
比较停顿区与目标声像。所有谱线共用峰值参照。历史 test mvp_0009 是 CRN 增益最大值，未取作本次演示，也未重跑。
