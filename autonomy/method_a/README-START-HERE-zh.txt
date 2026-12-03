AFN Method A 本地部署包 — 最佳验证模型 step_4701019
打包日期：2026-12-01；所有路径均从解压目录开始。

包含什么
1. weights/policy_state_dict.pt：约201万参数的纯推理权重，默认加载这个文件。
2. weights/training_checkpoint_4701019.pt：原始完整 checkpoint，保留优化器/RNG和来源信息；仅用于可信来源的恢复/审计。
3. depth_model/：Depth Anything V2 Small 的本地权重、模型配置和预处理配置，推理不需联网下载。
4. afn_local/、infer.py、replay_rgb.py：独立推理、相机投影、三帧历史和导航输出代码；不依赖 AirSim、DCC 或原来的绝对路径。
5. docs/：安装和接口文档、硬件接入边界、相机标定说明、原始项目接口合同和训练记录。
6. examples/：示例图像、观测和RGB+遥测回放输入。示例遥测是演示常量，不可当作真实飞行数据。
7. results/：最佳模型300场景VAL结果、训练/验证图及导出检查记录。
8. reference/：训练/基准源文件快照，供追溯；这些参考文件仍包含DCC路径，不是本地启动入口。

模型结果
训练累计500万步停止，停止原因是预算耗尽，不是确认收敛。
最佳有效checkpoint训练步数4,701,019；VAL成功208/300=69.3%，稀疏89%、中等72%、密集47%。
这是模型选择使用的验证集成绩，尚未独立TEST。后续实机/新模拟器表现没有验证。

首次运行（Windows NVIDIA，推荐Python3.12）
在PowerShell进入解压目录，执行：
  py -3.12 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv\Scripts\python.exe verify_bundle.py
  .\.venv\Scripts\python.exe infer.py --device cpu
  .\.venv\Scripts\python.exe infer.py --device cuda
  .\.venv\Scripts\python.exe replay_rgb.py --device cuda

安装需要联网；包内没有Python、NVIDIA驱动或pip wheel。模型文件已离线附带。
CUDA报错时先用CPU命令检查加载，再检查驱动及PyTorch CUDA环境。
仅CPU安装：把torch安装命令中的cu128改为cpu（Windows/Linux）。
Linux：python3.12 -m venv .venv，然后使用 .venv/bin/python 执行相同pip和脚本命令。
实际依赖版本见PROVENANCE.json；跨Windows/笔记本GPU的运行速度和数值差异需本机验证。
PyTorch版本安装参考：https://pytorch.org/get-started/previous-versions/

输出
infer.py输出动作编号/名称、概率、value和策略耗时。
replay_rgb.py输出 outputs/replay.jsonl 和 outputs/replay.summary.json。
回放输出的navigation_intent是目标速度/高度/航向，不是摇杆、电压或PWM信号。
程序不会连接遥控器或发送硬件控制信号。具体信号协议尚未提供，接入位置见docs/HARDWARE-INTEGRATION-zh.txt。

下一步
先完成加载和回放，再按docs/INPUT-OUTPUT-CONTRACT-zh.txt接入真实、同步的视频及遥测。
DJI Virtual Flight截图不能直接当作训练时的相机图像：需匹配视野/裁剪/内参，去除HUD，按10Hz构造时间历史。
你们的3050Ti 4GB需本机同时运行模拟器和推理测显存/延迟；包内CPU检查不代表已达10Hz。
