# ribofunc_v0：纯SH2科研试用软件

仅使用冻结的全量9069 KO SH2模型（760293参数，CPU FP32）；不使用LightGBM、树模型、k-mer或融合规则。
保持原训练模型参数，未重新训练。名称v0对应Python包版本0.0.0，独立命令为ribofunc-v0。
代码依赖仅torch2.6.0和numpy2.5.5，验证Python3.12；环境需另行具备PyTorch及其依赖。
软件包不包含真实16S序列、原始训练/验证/测试数据、KO训练标签、预测缓存或优化器状态。
self-test使用程序生成的合成序列；模型卡和KO清单属于模型元数据。

## Linux 离线安装

在可以访问 GitHub 的机器上获取完整仓库：

```bash
git clone --depth 1 https://github.com/zhangjie-zj/RiboFunc.git
```

如果服务器无法访问 GitHub，把整个 `RiboFunc` 目录复制到服务器，保留
`conda/offline-linux-64/bundle/` 里的全部文件。
在 Linux x86-64（glibc 2.28 或更新）上进入仓库后执行：

```bash
cd RiboFunc
bash conda/offline-linux-64/install.sh
"$HOME/.local/ribofunc-v0/bin/ribofunc-v0" verify
"$HOME/.local/ribofunc-v0/bin/ribofunc-v0" self-test --output-dir selftest_run01
```

仓库包含 Micromamba、Python 3.12、NumPy 2.5.5、CPU 版 PyTorch 2.6.0、其他 Conda 依赖和冻结的 SH2 模型。
安装脚本校验归档的 SHA-256，然后从本地文件安装。默认目录为 `$HOME/.local/ribofunc-v0`，
也可在安装脚本后传入其它尚不存在的目录。合成自测需要一个尚不存在的输出目录。

### 从源码安装

在本目录、已有 Python 3.12 的环境执行：

```bash
python -m pip install ./source
ribofunc-v0 verify --model model_bundle
```

## 预测

```bash
"$HOME/.local/ribofunc-v0/bin/ribofunc-v0" predict --fasta your_16s.fasta --output-dir predictions/run01 --threads 2 --batch-size 4 --top-k 50
```

从源码安装时，请传入模型目录：

```bash
ribofunc-v0 predict --model model_bundle --fasta your_16s.fasta --output-dir predictions/run01 --threads 2 --batch-size 4 --top-k 50
```

输入为唯一ID的FASTA；长度1200–1800 nt，ACGT占比至少0.99。
DNA IUPAC模糊位点通过QC后转成N；U、缺口、非法字符拒绝。不截断，不自动反向互补。
输出为未校准KO存在分数，没有阈值调用、基因拷贝数或丰度含义，短扩增子不在验证范围。
每次输出目录必须尚不存在，并位于model_bundle以外；失败时仅完成报告status=completed才可使用。

`sequence_scores.npz`保存scores、sequence_id和ko，始终含全部9069 KO；TSV默认每条序列前50项，
`--top-k 0`输出全部TSV。QC明细和prediction_report.json、artifact_hashes.json同时保存。
每条通过QC的16S还会生成`sequence_ko_scores/sequence_000001.tsv`等独立文件，
仅含`ko_id`、`presence_score`两列，始终列出全部9069个KO，按得分从高到低排序；
同分时保持模型KO清单顺序，不受`--top-k`限制。
`sequence_ko_scores_index.tsv`记录原始序列ID与文件路径的对应关系；编号按通过QC的输入顺序。
这些完整表也纳入`artifact_hashes.json`校验。无需额外命令参数。
所有输入被拒绝时输出QC报告，退出码2，不执行推理。

若需assembly聚合，增加`--assembly-map mapping.tsv`，TSV首行sequence_id和assembly_id，
实际制表符分隔，覆盖所有FASTA ID（包括被QC拒绝者），每个ID只出现一次。
同时输出assembly_scores.npz/.tsv、assembly_aggregation.tsv和rejected_assemblies.tsv。
每个assembly内不同的标准化DNA序列等权平均，完全相同的重复序列只计一次；
反向互补不折叠。每条输入记录仍保留自己的单序列结果，未提供映射时不猜测assembly归属。

## 版本与局限

info查看模型信息，verify检查SHA256，self-test核对合成QC、批量/单条一致性及重复序列聚合。
原历史assembly测试SH2 macro AP约0.5506950，不能当作任意单序列或新外部数据集的精度。
该软件使用SH2多尺度策略的任务适配实现，未加载Evo2预训练权重。
弱负例和注释来源局限保留；模型卡记录冻结来源和原SH2测试指标，不重新选模或计算测试性能。
上游Apache2许可证见licenses/UPSTREAM_APACHE2.txt和NOTICE.md。
