# 本机验收
迁移到独立 trial 目录。audit、tests、prepare、config、validation、charts、beam、listen 退出码均为 0。第八章适配器改为相对路径，并在内存跳过旧脚本的 sys.path.insert。第九章统计模块基于学习包 audit.py 扩展，输入来自本机第七章 per_utterance 和第五章 chapter5_test 的 MVDR_gcc_doa_practical_cov。保留第八章 plots.py 与第五章波束原图。
{
  "first": "20261224T034833Z_repeatability_655fec74",
  "second": "20261224T034838Z_repeatability_49b335cd",
  "sample_id": "mvp_0008",
  "checks": {
    "comparable": true,
    "sample": true,
    "frozen": true,
    "device": true,
    "stages": true,
    "doa": true,
    "method_status": true,
    "same_outputs": true,
    "sources": true,
    "length": true,
    "waveforms": true
  },
  "execution_status": [
    "SUCCESS",
    "SUCCESS"
  ],
  "tolerance": 1e-05,
  "max_absolute_errors": {
    "CRN_M3": 3.003515303134918e-08,
    "DAS_GCC_DOA": 0.0,
    "DAS_Oracle_DOA": 0.0,
    "M3_reference": 0.0,
    "MVDR_GCC_DOA_Practical_Covariance": 0.0,
    "MVDR_Oracle_DOA_Practical_Covariance": 0.0,
    "target_image_M3": 0.0
  },
  "passed": true
}
{"CONFIG": "SUCCESS", "DATA_VALIDATION": "SUCCESS", "DOA": "SUCCESS", "BEAMFORMING": "SUCCESS", "CRN": "SUCCESS", "OUTPUT": "SUCCESS", "EVALUATION": "SUCCESS"}
无效行会触发审计失败并指出 ID，只有通过全部校验的表才会汇总。仅核对历史表，未重新评估 test。图表读取 results 同源的 build 文件。原始波束图保留于 figures，复绘输出 build/beam.png。
