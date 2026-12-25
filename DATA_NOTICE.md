# 数据来源与引用

本项目的电池循环数据来自：

K. A. Severson, P. M. Attia, N. Jin, et al. *Data-driven prediction of battery cycle life before capacity degradation*. Nature Energy, 2019, 4(5): 383–391. DOI: 10.1038/s41560-019-0356-8.

- 原始数据：Severson 等公开的 124 节商业磷酸铁锂/石墨电池快充循环数据集，原始 `.mat` 文件采用 CC-BY-4.0 许可。
- 获取渠道：Hugging Face 数据集镜像 `bsebench-org/severson-2019-raw`。
- 本仓库中的 `data/processed/severson_cells.csv`、`data/processed/severson_cycles_clean.csv` 与 `data/processed/severson_dqlog_features_K*.csv`、`data/processed/severson_dq_features_K*.csv` 为上述数据的衍生处理结果，同样按 CC-BY-4.0 署名要求提供。
- 原始 `.mat` 与 40 MB 的 Qdlin 原始曲线缓存未包含在本仓库中；`src/prepare_severson.py`、`src/dq_features.py` 可从原始数据重新生成。

如使用本项目的数据或结果，请同时引用以上论文。

## 原始数据下载

1. 从 Hugging Face 获取三个原始文件：`2017-05-12_batchdata_updated_struct_errorcorrect.mat`、`2017-06-30_batchdata_updated_struct_errorcorrect.mat`、`2018-04-12_batchdata_updated_struct_errorcorrect.mat`。
2. 放入 `data/raw/severson/`。
3. 运行 `python src/prepare_severson.py` 与 `python src/clean_severson.py`，随后运行 `python src/dq_features.py` 重新生成处理表与特征缓存。
