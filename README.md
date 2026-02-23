# 峰 の AI Agent - Blender 智能助手

一个 Cursor 风格的 Blender AI Agent 插件，支持多种 AI 提供商。

## 功能特性

- 🤖 **智能 Agent** - 自动规划、执行、验证 Blender 操作
- 🔌 **多 API 支持** - DeepSeek、OpenAI、Claude、Gemini、自定义 API
- 📸 **截图验证** - 执行后自动截图让 AI 验证结果
- 📚 **示例库** - 录制操作、保存场景作为 few-shot 示例
- 💾 **会话管理** - 多会话支持，保留对话历史
- 🔍 **API 检测** - 联网获取 Blender API 文档，检测版本兼容性

## 安装

1. 下载本仓库
2. 在 Blender 中：编辑 → 偏好设置 → 插件 → 从磁盘安装
3. 选择整个文件夹或打包的 zip 文件
4. 启用插件

## 配置

1. 在 N 面板找到 "AI Agent" 标签
2. 点击设置图标 ⚙️
3. 选择 API 提供商或使用自定义 API
4. 填写 API Key 和 Model ID
5. 点击「保存设置」

### 支持的 API 提供商

| 提供商 | 官方地址 | 推荐模型 |
|--------|----------|----------|
| DeepSeek | api.deepseek.com | deepseek-chat |
| OpenAI | api.openai.com | gpt-4o |
| Claude | api.anthropic.com | claude-sonnet-4-20250514 |
| Gemini | generativelanguage.googleapis.com | gemini-2.0-flash |
| 自定义 | 任意 OpenAI 兼容 API | - |

### 自定义 API 智能补全

输入 Base URL 后会自动补全端点：
- `https://api.example.com` → `https://api.example.com/v1/chat/completions`

## 使用方法

1. 在输入框输入你的目标，例如："创建一个红色的立方体"
2. 点击发送或按 Enter
3. Agent 会自动：
   - 分析场景上下文
   - 制定执行计划
   - 逐步执行代码
   - 验证执行结果

## 运行模式

- **Agent 模式** - 全自动执行
- **Ask 模式** - 每步询问确认

## 文件结构

```
AI助手/
├── __init__.py          # 主插件文件
├── mcp_tools.py         # MCP 工具集
├── examples_manager.py  # 示例库管理
├── session_manager.py   # 会话管理
├── blender_manifest.toml # Blender 4.2+ 扩展清单
└── examples/            # 示例库目录（用户数据）
```

## 系统要求

- Blender 4.2.0 或更高版本
- 网络连接（用于 API 调用）

## 许可证

MIT License

## 作者

姺峰
