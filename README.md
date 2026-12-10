# HE–FSS boundary experiments

Windows x64 的真实密码边界实验：CKKS 仿射/卷积抽样点积、分阶段有限转换、DCF/双向 OT 或 SCI 整数 ReLU、GC 安全进位、双密文回流。保留 baseline/circuit/native 消融、认证建链与随机 OT 捎带、预处理方监听/记录保护和小数残差演示。

真实样例是 YOLOv8s 首层 Conv+BN 的4096个抽样输出，每个27项点积；原模型 SiLU 不变，另测 ReLU。范围是单边界原型，完整多层密态 YOLO 检测与统一数值/组合安全证明不在已实现范围内。

## 安装与构建

需要 Windows x64、AVX2/AES/PCLMUL CPU、Python **3.10 x64**、Rust **1.98.1** MSVC 工具链。MSVC 14.44、SDK、Clang20.1.8、OpenSSL3.0.16 和作者依赖由脚本按固定地址及 SHA256 下载到仓库外，无系统级安装。源项目路径不参与运行或构建。

```powershell
# Python 3.10 已在 PATH；也可 -Python 指定其绝对路径
./scripts/install.ps1 -Python python -Build -Plot
# Rust 已在 PATH，或将 rustc/cargo 放在 $env:HEFSS_HOME/tools/rust/bin
./scripts/build.ps1
./run.ps1 check
```

默认外部目录为仓库同级 `<仓库名>-local`；可在所有命令前设置 `$env:HEFSS_HOME='E:/he-fss-deps'`。里面分开保存 `venv`、`tools`、`sources`、`stage`、`cargo`、`build`、`native`、`downloads` 和 `outputs`。`HEFSS_OUTPUT_DIR` 可另外指定输出位置。不要把 HEFSS_HOME 放进仓库。

核心依赖在 requirements.txt，测试在 requirements-dev.txt；构建、绘图、可选模型提取分别在 requirements-build/plot/extract.txt。**默认使用预提取样例，不需要 PyTorch、Ultralytics 或训练环境。** `./scripts/build.ps1 -Offline` 仅跳过原生源码/工具包下载；首次Cargo编译仍可能下载锁定crate。Rust未安装时，可先用官方rustup安装 `1.98.1-x86_64-pc-windows-msvc`。

## 实验入口

```powershell
./run.ps1 check                         # 测试+真实后端小检查+4096真实点积两路径/两RTT
./run.ps1 real --check-only             # 同一真实样例，DCF/OT与SCI，本机/仿真80ms各一次
./run.ps1 real                          # 各条件5预热+20正式，含完整边界/内嵌ReLU统计
./run.ps1 synthetic --smoke             # 64元素三版本与两种进位回流功能检查
./run.ps1 synthetic                     # 完整受控三版本消融；保留所有正式记录
./run.ps1 relu --smoke                  # 独立DCF/OT和SCI整数ReLU
./run.ps1 channel --smoke               # A1/A2建链及A2/A3随机OT捎带
./run.ps1 demos --smoke                 # 监听与残差演示
./run.ps1 good-event --check-only       # 精确余量观测，另检查协议输出错误
./run.ps1 stats --input <输出目录> --plot
# 功能样本只能这样画图，不能作为正式性能结论
./run.ps1 stats --input <功能检查目录> --functional --plot
```

`check` 和真实批次支持 `--output <新目录> --resume`。检查按步骤保存结果；已失败记录不会静默重测。代码、参数或DLL变化后使用新输出目录。正式统计仍为5次预热/20次测量、样本标准差；功能检查不构成性能统计。

在线计时从C上传输入密文到S完成回流密文内存序列化。注册、输入加密、预处理、磁盘写入与独立验收在在线之外。字节计真实应用帧一次，含帧长/认证/nonce/tag，不含TCP/IP头。80ms由延迟代理仿真。

## 数据、数值与可选提取

唯一小样例及来源 JSON 在 `results/workloads/yolov8s_bus_model0_f12_verified.*`；参数集中在 `configs/experiment.json`，余弦表为固定p40。k32/f12和半整数远离零取整不变；合成输入scale2^30/shift58，真实输入2^44、转换scale2^38/shift66。不要只改配置位宽就宣称支持新语义。

```powershell
./scripts/install.ps1 -Python python -Extract
./run.ps1 extract --weights E:/models/yolov8s.pt --image E:/images/bus.jpg --output E:/runs/new.npz
# 可选Conv+BN/patch映射测试，不下载模型或训练
& "$env:HEFSS_HOME/venv/Scripts/python.exe" -B -m pytest tests/optional/test_yolo_torch.py -q
```

提取只做CPU前向、复制参数BN折叠及定点参考，不训练模型。模型/图片由使用者提供，来源哈希会记录。

## 验收、已知问题和体积

`check` 实际运行真实DCF、ROT、SCI和GC，覆盖原版/两种优化、进位、建链、两条真实激活路径及严格整数验收。检查输出包含逐项状态、源/DLL哈希和加载路径；中断可恢复，失败保留。新测量与旧论文结果分离，仓库不携带历史性能数字。

已知：原实现曾出现 G 三个谓词为true但实际转换整数错误的反例；根因尚未定位。本仓库不改变G定义、不放宽数值标准，`check/real`另检所有协议输出，`good-event`命令也会因协议错误而失败。最小回归见 tests/test_migration.py。历史原始记录校验与Word公式验收不属于当前源码仓库测试；已由新运行记录、trace与来源检查替代，旧材料没有复制进来。

源码与样例约1.75MiB（其中样例约1.21MiB），没有随目录捆绑环境、编译器、模型或构建产物。本机外部环境、可选CPU提取包、编译工具、源码及下载/构建缓存共约4.52GiB（逻辑文件大小，含全部缓存），不能将源码体积视为整个系统体积。各组件许可及固定来源见 THIRD_PARTY.md 和 licenses/。

2026-11-04 Windows x64 验收：34项核心测试、1项可选卷积测试及21项公开入口/恢复检查通过。新提取的20个数值/布局数组与原样例逐字节一致；真实DCF/OT和SCI两路径在本机/仿真RTT80均通过严格整数验收。源目录57,215个文件的增删及大小/修改时间变化均为0；7份原生算法源码及41项Python算法结构与源项目一致。简要结果见 `VALIDATION.json`。这些是功能验收，不是论文性能复测。

SCI作者ABI不导出独立符号份额，该项标为未测；两条路径的转换、ReLU、进位和回流均按严格整数参考验收。
