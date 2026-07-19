---
description: 启动中文语音对话助手。在后台运行语音识别和合成进程，通过语音与 Claude Code 对话。
argument-hint: "[start | stop | status]"
---

# /voice — 中文语音对话

通过语音与 Claude Code 进行中文对话。启动后说 **"Hey Claude"** 唤醒。

## 命令

- `/voice start`  — 启动语音助手
- `/voice stop`   — 停止语音助手
- `/voice status` — 查看运行状态

## 工作流程

1. 用户说 `/voice start`
2. 检查 Python 依赖（首次运行时自动安装）
3. 检查模型文件（首次运行时自动下载）
4. 启动后台 Python 进程（语音助手）
5. 进程持续运行，监听麦克风
6. 用户说 `/voice stop` 停止进程

## 语音助手行为

- **IDLE 状态**：仅监听唤醒词 "Hey Claude"
- **ACTIVE 状态**：持续语音对话，无需每句都说唤醒词
- **COOLDOWN 状态**：静默 20 秒后自动退出
- **主动退出**：说「再见」「拜拜」「退下」立即退出

## 播报策略

- ✅ 播报：对话内容和任务完成提醒
- ❌ 不播报：工具调用过程（thinking / tool_use）

## 记忆功能

- 每轮对话自动保存重要内容
- 下次对话自动注入相关记忆

## 技术说明

- STT：faster-whisper medium（本地 GPU 加速）
- TTS：Edge-TTS zh-CN-YunxiNeural（免费云端合成）
- 唤醒词：sherpa-onnx KWS（本地 CPU）
- VAD：Silero VAD（本地 CPU）
- 上下文：通过剪贴板注入 Claude Code 终端共享会话
