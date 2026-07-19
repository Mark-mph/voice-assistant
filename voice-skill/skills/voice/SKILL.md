---
name: voice
description: 中文语音对话助手 — 通过语音与 Claude Code 直接对话
argument-hint: "[start | stop | status]"
---

# 语音对话助手

通过语音与 Claude Code 进行中文对话，类似车载语音助手或豆包语音对话功能。

## 用法

- `/voice start`  — 启动语音助手（后台进程）
- `/voice stop`   — 停止语音助手
- `/voice status` — 查看语音助手运行状态

## 唤醒方式

在语音助手启动后，说 **"Hey Claude"**（英文发音）即可唤醒。

## 对话中

- 唤醒后无需每句话都说唤醒词，可以直接连续对话
- 静默 20 秒后自动退出对话，需要重新唤醒
- 说「再见」「拜拜」「退下」可立即退出对话

## 特性

- 中文语音识别（本地 GPU 加速）、中文语音播报
- 共享当前 Claude Code 会话上下文
- 自动记忆重要对话内容
- 只播报对话内容，不播报工具执行过程

## 实现

此 Skill 启动一个 Python 后台进程，通过剪贴板+键盘模拟将语音转写文本注入 Claude Code 终端，
并通过监控会话文件捕获 Claude 回复进行语音播报。
