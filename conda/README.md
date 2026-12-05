# 构建 RiboFunc v0 的 Conda 包

在包含 Conda、`conda-package-handling`、pip、Setuptools（75 或更新）和 wheel 的环境中，
从仓库根目录执行：

```bash
python conda/build_package.py
```

构建脚本使用本地 `source/` 编译纯 Python wheel，经模型 SHA-256 校验后，用 Conda 的归档库生成
`conda/channel/noarch/ribofunc-v0-0.0.0-0.conda` 和对应的 `repodata.json`。
部署 channel 时请保留 `noarch` 目录和这两个文件。构建无需下载安装推理依赖。

安装后可用 `ribofunc-v0 verify` 校验模型和编码器源码，
并用 `ribofunc-v0 self-test --output-dir selftest_run01` 在新目录中运行合成数据测试。
