# Towards Reliable Underwater Vehicle Control

2026 年 12 月 21–22 日 FinsROV 空载实机闭环试验的源码快照。默认代码对应分通道 TCST、垂向增益 3.75、深度权重 300。该配置来自空载参数扫描，尚需独立带载验证。

## 从哪里读起

- [实机入口](hardware/field.py) 与 [任务编排](hardware/tools/run_tracking_comparison.py) 负责生成方案、检查来源、管理直线和八字试验。
- [在线估计器](hardware/tools/tcst_calibrated_bias.py) 与 [G1 预测器](hardware/tools/g1_mpc.py) 分别完成通道死区更新和补偿注入。垂向增益作用于原始估计的副本，之后执行六维范数和变化率限制，再按预测步传播。估计器内部状态不乘增益。
- [MPC](hardware/tools/fossen_mpc.py)、[C++ 内核](hardware/tools/fossen_mpc_kernel.cpp)、[多步偏置](hardware/tools/multistep_bias.py) 与 [EKF](hardware/ros2_ws/src/state_estimation/state_estimation)。
- [模型和标定](hardware/assets) 包括冻结的 G1、训练元数据、数值验证集和垂向 EKF 配置。Underwater-Adaptive-Dynamics 提供本次使用的 finshybrid 模块和标定参数。
- vertical_ekf_review_20261221 包含历史数据重处理和重训脚本。analysis 按原目录归档回放、扫描及复核脚本。它们依赖原实验目录结构、历史日志或生成的中间文件。使用时按对应批次目录合并脚本并检查路径。未附带采集日志、训练录包、固件、运行时二进制或 ROS 安装目录。

## 离线验证

在仓库根目录使用 Python 3.10+ 和 NumPy。以下命令只检查文件和计算模型，无需 ROS 或设备。不要使用 Python 的 -O 模式。

```bash
python3 profiles.py
python3 verify_offline.py
```

第一条检查 16 个实测批次的文件 SHA-256。第二条用 1,690 条验证转移复算六通道创新标准差，检查 α=3.75 的估计状态与输出限幅。验证集用于标定，不代表独立闭环测试。

## 还原批次

hardware 保存共享代码。profiles 下每个批次仅保存差异文件。还原工具按清单选择文件，保留原始源码及校验值。使用空的目标目录，已有同名批次会被拒绝。

```bash
python3 profiles.py FinsSim-g1-ekf-alpha375_20261222 --workspace ./restored
```

| 目录名中的标识 | 试验 |
|---|---|
| pilot | G1 无偏置、多步偏置及初版 TCST |
| fossen | Fossen 基线 |
| decay-six / decay-kappa2p5 | 统一传播系数 0.7，分别使用 κ=20 和 2.5 |
| channel-beta | 分通道传播，垂向增益 1 |
| q450 / q600 | 分通道传播，深度位置权重 450 / 600 |
| alpha190 至 alpha400 | 垂向增益 1.90、2.15、2.50、2.75、3.00、3.25、3.50、3.75、4.00 |

增益组固定 βₚ = [0.85, 1, 0.40, 0.70, 0.70, 0.70]、κ=2.5、水平和深度权重 350 / 300。控制周期 50 ms，模型和偏置观测网格 100 ms，预测域 8 步。

## 实验主机的离线准备

实机部署依赖原有的 Linux、ROS 2 Humble、编译器、FinsSim-private、FineSUB-v4pro1 固件构建和历史参考批次。保留实验主机原有 Underwater-Adaptive-Dynamics 依赖和固件哈希检查。仓库不包含完整主机环境。原始训练元数据保留了采集主机路径，附带的方法说明去除了内部工作记录链接。

在原有实验工作区下还原到未使用的批次目录。不要覆盖已有 sessions。实验工作区必须实际包含参考批次。以下为原机上复核的链接布局，W 为该工作区的绝对路径，当前目录为新还原的批次。

```bash
set -eu
: "${W:?Set W to the experiment workspace first}"
mkdir -p ros2_ws/runtime/fossen_mpc
for item in .venv install runtime/fossen_mpc/controller.lock; do
  test -e "$W/FinsSim-private/ros2_ws/$item"
  ln -sT "$W/FinsSim-private/ros2_ws/$item" "ros2_ws/$item"
done
./field.sh prepare
./field.sh check
```

prepare / check 为离线操作。所有批次须共用原控制器锁。请保留来源校验、传感器新鲜度、手柄确认和急停保护。实机操作由现场人员核对负载、定位、状态估计和设备配置后执行。仓库没有自动启动实机的步骤。

各组件的授权和第三方声明见 hardware 与 Underwater-Adaptive-Dynamics 下的 LICENSE、NOTICE 及 THIRD_PARTY_NOTICES.md。
