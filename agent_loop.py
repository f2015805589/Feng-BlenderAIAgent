# ------------------------------------------------------------
#  Agentic Loop - 真正的 Tool-Use 闭环引擎
# ------------------------------------------------------------
#  参考 Claude Code 的 queryLoop 架构：
#    messages → LLM → tool_use → tool_result → messages → ...
#
#  核心改进（相比原 AsyncAgentCore）：
#  1. 真正的 tool_use/tool_result 多轮闭环（而非单次 prompt）
#  2. 完整消息历史传递（multi-turn messages）
#  3. LLM 自主选择何时调用哪个工具
#  4. 支持 OpenAI Function Calling 和 Anthropic Tool Use 协议
#  5. 执行错误自动反馈给 LLM 进行针对性修复
#  6. 最大 turn 数 + token 预算双重保护
# ------------------------------------------------------------

import json
import ssl
import urllib.request
import urllib.error
import threading
import queue as queue_module

from .mcp_tools import MinimalCodeExecutor, BlenderRAG, BlenderVerifier
from .local_cache import SceneContextCache, SystemPromptCache

# ------------------------------------------------------------
#  工具定义 (OpenAI Function Calling 格式，兼容主流 API)
# ------------------------------------------------------------

BLENDER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_scene_context",
            "description": (
                "获取当前 Blender 场景的完整状态，包括所有物体、材质、修改器、动画、相机等信息。"
                "在需要了解场景现状或确认操作效果时调用此工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_info",
            "description": "获取指定物体的详细信息（精确位置、尺寸、世界包围盒、材质节点参数、修改器、动画等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "物体名称，例如 'Cube' 或 'Sphere.001'",
                    }
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": (
                "在 Blender 中执行 Python 代码。支持完整的 bpy/bmesh/mathutils API。\n"
                "已预导入：bpy, C(=bpy.context), D(=bpy.data), O(=bpy.ops), "
                "math, random, json, bmesh, Vector, Matrix, Euler, Quaternion, Color。\n"
                "用 log(msg) 输出信息。代码执行失败时会返回详细错误和 traceback。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "要执行的 Python 代码",
                    },
                    "description": {
                        "type": "string",
                        "description": "这段代码的功能描述（简短，用于日志显示）",
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_scene",
            "description": "批量验证场景状态是否符合预期，返回每项检查的通过/失败结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expectations": {
                        "type": "array",
                        "description": (
                            "验证条件列表，支持以下类型：\n"
                            "- {\"type\": \"object_exists\", \"name\": \"Cube\"}\n"
                            "- {\"type\": \"object_not_exists\", \"name\": \"OldObject\"}\n"
                            "- {\"type\": \"property\", \"name\": \"Cube\", \"prop\": \"location\", \"value\": [0,0,0]}\n"
                            "- {\"type\": \"object_count\", \"count\": 3}"
                        ),
                        "items": {"type": "object"},
                    }
                },
                "required": ["expectations"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_viewport_screenshot",
            "description": (
                "截取当前 Blender 3D 视口截图，直接观察场景的视觉效果。\n"
                "何时使用：\n"
                "- 执行 execute_code 后需要直观确认效果（材质颜色、物体形状、位置是否正确）\n"
                "- 用户描述了视觉目标（如'看起来像石头'、'有光感'）时\n"
                "- 结构化数据无法完全表达视觉效果时（材质节点、灯光氛围）\n"
                "- 调试位置/缩放时需要直观对比\n"
                "何时不需要：纯数值操作（位置坐标已知、数学计算）可跳过截图直接用 get_object_info 验证。\n"
                "注意：截图会消耗额外 token，仅在有视觉判断需求时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "focus_objects": {
                        "type": "boolean",
                        "description": "截图前是否聚焦到场景中的所有物体（默认 true，确保物体在视野内）",
                    },
                    "view_hint": {
                        "type": "string",
                        "description": "可选：期望的视角提示，如 'front'、'top'、'perspective'（当前视角）",
                    },
                },
                "required": [],
            },
        },
    },
]

# Anthropic 格式工具定义（用于 Claude API）
BLENDER_TOOLS_ANTHROPIC = [
    {
        "name": "get_scene_context",
        "description": (
            "获取当前 Blender 场景的完整状态，包括所有物体、材质、修改器、动画、相机等信息。"
            "在需要了解场景现状或确认操作效果时调用此工具。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_object_info",
        "description": "获取指定物体的详细信息（精确位置、尺寸、世界包围盒、材质节点参数、修改器、动画等）。",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "物体名称，例如 'Cube' 或 'Sphere.001'",
                }
            },
            "required": ["name"],
        },
    },
    {
        "name": "execute_code",
        "description": (
            "在 Blender 中执行 Python 代码。支持完整的 bpy/bmesh/mathutils API。\n"
            "已预导入：bpy, C(=bpy.context), D(=bpy.data), O(=bpy.ops), "
            "math, random, json, bmesh, Vector, Matrix, Euler, Quaternion, Color。\n"
            "用 log(msg) 输出信息。代码执行失败时会返回详细错误和 traceback。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "要执行的 Python 代码",
                },
                "description": {
                    "type": "string",
                    "description": "这段代码的功能描述（简短，用于日志显示）",
                },
            },
            "required": ["code"],
        },
    },
    {
        "name": "verify_scene",
        "description": "批量验证场景状态是否符合预期，返回每项检查的通过/失败结果。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expectations": {
                    "type": "array",
                    "description": (
                        "验证条件列表，支持以下类型：\n"
                        "- {\"type\": \"object_exists\", \"name\": \"Cube\"}\n"
                        "- {\"type\": \"object_not_exists\", \"name\": \"OldObject\"}\n"
                        "- {\"type\": \"property\", \"name\": \"Cube\", \"prop\": \"location\", \"value\": [0,0,0]}\n"
                        "- {\"type\": \"object_count\", \"count\": 3}"
                    ),
                    "items": {"type": "object"},
                }
            },
            "required": ["expectations"],
        },
    },
    {
        "name": "get_viewport_screenshot",
        "description": (
            "截取当前 Blender 3D 视口截图，直接观察场景的视觉效果。\n"
            "何时使用：执行操作后需要直观确认效果（材质颜色、物体形状、位置、灯光氛围）时。\n"
            "何时不需要：纯数值操作可直接用 get_object_info 验证。\n"
            "注意：截图会消耗额外 token，仅在有视觉判断需求时调用。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "focus_objects": {
                    "type": "boolean",
                    "description": "截图前是否聚焦到场景中的所有物体",
                },
                "view_hint": {
                    "type": "string",
                    "description": "期望的视角提示，如 'front'、'top'、'perspective'",
                },
            },
            "required": [],
        },
    },
]


# ------------------------------------------------------------
#  System Prompt
# ------------------------------------------------------------

AGENTIC_SYSTEM_PROMPT = """你是一个 Blender 3D 自主操作 Agent。你通过调用工具来完成用户的目标。

## 可用工具与使用时机
- get_scene_context：了解场景整体状态（物体列表、材质、动画等文字描述）
- get_object_info：查看某个物体的精确数值参数
- execute_code：在 Blender 中执行 Python 代码
- verify_scene：最终验证场景结构是否正确（物体是否存在、数量、属性）
- get_viewport_screenshot：截取视口图像，直接观察视觉效果
  * 在设置材质颜色/外观后调用，直观确认效果
  * 在需要判断"看起来对不对"时调用（灯光氛围、形状比例、颜色）
  * 纯数值操作（坐标、计数）不需要截图，用 get_object_info 即可

## 工作流程
1. 用 get_scene_context 了解初始场景
2. 制定计划，分步执行
3. 每个 execute_code 只做一件事（原子操作）
4. 视觉类操作（材质/灯光/形状）后用 get_viewport_screenshot 确认效果
5. 数值类操作后用 get_object_info 确认
6. 出错时分析 traceback 并修正（不重复相同的代码）
7. 最终用 verify_scene 做结构验证

## 代码编写规则（execute_code）
1. 取消全选后再创建物体：bpy.ops.object.select_all(action='DESELECT')
2. 创建物体后立即用 bpy.context.active_object 获取引用
3. 操作已有物体前先选中并设为 active：
   obj = bpy.data.objects['Name']
   bpy.ops.object.select_all(action='DESELECT')
   obj.select_set(True)
   bpy.context.view_layer.objects.active = obj
4. 旋转用弧度（math.radians(90)），颜色范围 0.0-1.0
5. 模式切换：if bpy.context.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
6. 每段代码加 log() 输出关键步骤，方便调试

## 材质快速参考
```python
mat = bpy.data.materials.new(name="Mat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get('Principled BSDF')
bsdf.inputs['Base Color'].default_value = (R, G, B, 1.0)
bsdf.inputs['Metallic'].default_value = 0.0   # 0=非金属, 1=金属
bsdf.inputs['Roughness'].default_value = 0.5  # 0=光滑, 1=粗糙
obj.data.materials.append(mat)
```

## 策略
- 达成目标后结束，不要做多余操作
- 不确定效果时截图，而不是盲目继续"""


# ------------------------------------------------------------
#  工具执行器（主线程调度）
# ------------------------------------------------------------

class ToolExecutor:
    """在主线程执行工具调用，通过 Event 同步结果"""

    def __init__(self, log_queue, exec_done_event, exec_result_dict,
                 screenshot_done_event, screenshot_result_dict):
        self.log_queue = log_queue
        self.exec_done_event = exec_done_event
        self.exec_result = exec_result_dict
        self.screenshot_done_event = screenshot_done_event
        self.screenshot_result = screenshot_result_dict

    def execute_tool(self, tool_name: str, tool_input: dict, stop_check) -> str:
        """执行工具并返回结果字符串"""
        if stop_check():
            return "[已停止]"

        if tool_name == "get_scene_context":
            # 使用 SceneContextCache：5秒内重复调用只扫描一次
            cached = SceneContextCache.get()
            if cached is not None:
                return cached + "\n[注：来自5s内场景缓存]"
            result = BlenderRAG.get_scene_context_text()
            SceneContextCache.set(result)
            return result

        elif tool_name == "get_object_info":
            return BlenderRAG.get_object_info_text(tool_input.get("name", ""))

        elif tool_name == "execute_code":
            code = tool_input.get("code", "")
            desc = tool_input.get("description", "执行代码")
            if not code.strip():
                return "[错误] 代码为空"
            result = self._execute_code_sync(code, desc, stop_check)
            # 代码执行后使场景上下文缓存失效
            if "[成功]" in result:
                SceneContextCache.invalidate()
            return result

        elif tool_name == "verify_scene":
            expectations = tool_input.get("expectations", [])
            result = BlenderVerifier.verify_expectations(expectations)
            return BlenderVerifier.format_report(result)

        elif tool_name == "get_viewport_screenshot":
            focus = tool_input.get("focus_objects", True)
            view_hint = tool_input.get("view_hint", "")
            return self._screenshot_sync(focus, view_hint, stop_check)

        else:
            return f"[错误] 未知工具: {tool_name}"

    def _screenshot_sync(self, focus_objects: bool, view_hint: str, stop_check) -> str:
        """
        向主线程请求截图，返回可嵌入消息的 base64 图像数据或错误信息。
        截图结果以特殊标记格式返回，由 AgentLoopEngine 识别并转换为 image content block。
        """
        if not self.screenshot_done_event or not self.screenshot_result:
            return "[截图] 截图功能未初始化"

        # 如果需要聚焦，先执行聚焦代码
        if focus_objects:
            focus_code = (
                "import bpy\n"
                "bpy.ops.object.select_all(action='SELECT')\n"
                "for area in bpy.context.screen.areas:\n"
                "    if area.type == 'VIEW_3D':\n"
                "        with bpy.context.temp_override(area=area, region=area.regions[-1]):\n"
                "            bpy.ops.view3d.view_selected()\n"
                "        break\n"
                "bpy.ops.object.select_all(action='DESELECT')\n"
            )
            self._execute_code_sync(focus_code, "聚焦视图", stop_check)
            import time
            time.sleep(0.15)  # 等待视口刷新

        # 请求主线程截图
        self.screenshot_done_event.clear()
        self.screenshot_result["image_base64"] = ""
        self.screenshot_result["error"] = ""
        self.log_queue.put({"type": "screenshot"})

        if not self.screenshot_done_event.wait(timeout=15.0):
            return "[截图] 截图超时"

        if self.screenshot_result.get("error"):
            return f"[截图] 截图失败: {self.screenshot_result['error']}"

        b64 = self.screenshot_result.get("image_base64", "")
        if not b64:
            return "[截图] 截图为空（3D 视口可能未打开）"

        # 返回特殊标记，由 AgentLoopEngine 解析为图像 content block
        return f"__SCREENSHOT_BASE64__:{b64}"

    def _execute_code_sync(self, code: str, description: str, stop_check) -> str:
        """向主线程发送代码执行请求，同步等待结果"""
        self.exec_done_event.clear()
        self.exec_result["logs"] = []
        self.exec_result["status"] = ""

        self.log_queue.put({
            "type": "exec_code",
            "code": code,
            "step_id": "agentic",
            "description": description,
        })

        # 等待主线程执行完成（最多 90 秒）
        deadline = 90.0
        if not self.exec_done_event.wait(timeout=deadline):
            return f"[错误] 代码执行超时（>{deadline}s）"

        logs = self.exec_result["logs"]
        status = self.exec_result["status"]
        log_text = "\n".join(logs) if logs else ""

        if status == "Success":
            return f"[成功]\n{log_text}" if log_text else "[成功] 代码执行完成"
        else:
            return f"[失败] {status}\n{log_text}"


# ------------------------------------------------------------
#  API 调用层（支持 OpenAI 和 Anthropic）
# ------------------------------------------------------------

def _call_with_tools_openai(base_url: str, api_key: str, model_id: str,
                             system_prompt: str, messages: list,
                             tools: list, timeout: int = 120,
                             max_tokens: int = 8192) -> dict:
    """OpenAI 兼容格式的 tool_use 调用"""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    msgs = [{"role": "system", "content": system_prompt}] + messages
    body = {
        "model": model_id,
        "messages": msgs,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_with_tools_anthropic(base_url: str, api_key: str, model_id: str,
                                system_prompt: str, messages: list,
                                tools: list, timeout: int = 120,
                                max_tokens: int = 8192) -> dict:
    """Anthropic 原生格式的 tool_use 调用"""
    url = base_url.rstrip("/") + "/v1/messages"
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    body = {
        "model": model_id,
        "system": system_prompt,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_tool_calls_openai(response: dict) -> list:
    """从 OpenAI 格式的响应中解析 tool_calls"""
    tool_calls = []
    choices = response.get("choices", [])
    if not choices:
        return tool_calls
    msg = choices[0].get("message", {})
    finish_reason = choices[0].get("finish_reason", "")
    assistant_text = msg.get("content", "") or ""

    raw_calls = msg.get("tool_calls", []) or []
    for tc in raw_calls:
        func = tc.get("function", {})
        try:
            args = json.loads(func.get("arguments", "{}"))
        except Exception:
            args = {}
        tool_calls.append({
            "id": tc.get("id", ""),
            "name": func.get("name", ""),
            "input": args,
        })

    return tool_calls, assistant_text, finish_reason


def _parse_tool_calls_anthropic(response: dict) -> tuple:
    """从 Anthropic 格式的响应中解析 tool_use"""
    tool_calls = []
    assistant_text = ""
    stop_reason = response.get("stop_reason", "")

    content = response.get("content", [])
    for block in content:
        if block.get("type") == "text":
            assistant_text += block.get("text", "")
        elif block.get("type") == "tool_use":
            tool_calls.append({
                "id": block.get("id", ""),
                "name": block.get("name", ""),
                "input": block.get("input", {}),
            })

    finish_reason = "tool_calls" if tool_calls else stop_reason
    return tool_calls, assistant_text, finish_reason


def _build_assistant_message_openai(text: str, tool_calls: list) -> dict:
    """构造 OpenAI 格式的 assistant 消息"""
    msg = {"role": "assistant"}
    if text:
        msg["content"] = text
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["input"], ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ]
    if not text and not tool_calls:
        msg["content"] = ""
    return msg


def _build_tool_result_messages_openai(tool_calls: list, results: list) -> list:
    """构造 OpenAI 格式的 tool result 消息列表"""
    return [
        {
            "role": "tool",
            "tool_call_id": tc["id"],
            "content": result,
        }
        for tc, result in zip(tool_calls, results)
    ]


def _build_assistant_message_anthropic(text: str, tool_calls: list, raw_content: list) -> dict:
    """构造 Anthropic 格式的 assistant 消息（保留原始 content 块）"""
    return {
        "role": "assistant",
        "content": raw_content,
    }


def _build_tool_result_messages_anthropic(tool_calls: list, results: list) -> dict:
    """构造 Anthropic 格式的 tool_result 用户消息"""
    content = []
    for tc, result in zip(tool_calls, results):
        content.append({
            "type": "tool_result",
            "tool_use_id": tc["id"],
            "content": result,
        })
    return {"role": "user", "content": content}


# ------------------------------------------------------------
#  Agentic Loop 引擎
# ------------------------------------------------------------

class AgentLoopEngine:
    """
    真正的 Agentic Tool-Call Loop，参考 Claude Code queryLoop：
    messages → LLM(with tools) → tool_use → execute → tool_result → messages → ...

    新增机制（对标 Claude Code）：
    - Context 自动裁剪：messages 超长时压缩旧 tool_result（对标 autocompact）
    - Token Budget 守卫：累计 token 接近上限时 nudge 模型收尾（对标 checkTokenBudget）
    - Session Memory：完成后提炼操作摘要持久化（对标 extractMemories / session memory）
    - 可恢复错误处理：API 错误分类重试（对标 withhold-and-retry）
    """

    MAX_TURNS = 40
    MAX_CONSECUTIVE_ERRORS = 3

    # Context 裁剪阈值（粗略字符数估算，避免依赖 tiktoken）
    # 1 token ≈ 4 chars for English/code；中文约 2 chars/token
    # 128k tokens context ≈ 400k chars；保守取 300k chars 作为警戒线
    CONTEXT_TRIM_THRESHOLD = 280_000    # chars，超过时触发 tool_result 截断
    CONTEXT_TRIM_TARGET = 180_000       # chars，裁剪后目标体积
    TOOL_RESULT_KEEP_CHARS = 500        # 每条 tool_result 保留的摘要长度

    # Token Budget 守卫
    TOKEN_BUDGET_WARNING = 0.80         # 累计 token 超过 max_tokens 的 80% 时警告
    TOKEN_BUDGET_CRITICAL = 0.95        # 超过 95% 时强制要求收尾

    def __init__(self, base_url: str, api_key: str, model_id: str,
                 provider: str, log_queue, exec_done_event, exec_result_dict,
                 screenshot_done_event, screenshot_result_dict,
                 result_queue, stop_flag_ref,
                 max_tokens: int = 8192, timeout: int = 120,
                 project_context: str = "",
                 version_info: str = "",
                 examples_context: str = ""):
        self.base_url = base_url
        self.api_key = api_key
        self.model_id = model_id
        self.provider = provider
        self.log_queue = log_queue
        self.result_queue = result_queue
        self.stop_flag_ref = stop_flag_ref
        self.max_tokens = max_tokens
        self.timeout = timeout

        # 注入的稳定上下文（类似 Claude Code 的 claudeMd + systemContext）
        self.project_context = project_context
        self.version_info = version_info
        self.examples_context = examples_context

        self.tool_executor = ToolExecutor(
            log_queue, exec_done_event, exec_result_dict,
            screenshot_done_event, screenshot_result_dict,
        )

        # 消息历史（multi-turn）
        self.messages: list = []
        self.turn_count = 0
        self.consecutive_errors = 0

        # Token 统计（用于 budget 守卫）
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.trim_count = 0          # 已触发裁剪次数
        self.budget_warned = False   # 是否已发送 budget 警告

        # 是否使用 Anthropic 格式
        self._use_anthropic = (provider == "claude")

    def _log(self, msg: str, phase: str = None):
        self.log_queue.put({"type": "log", "msg": msg, "phase": phase or "running"})

    def _stopped(self) -> bool:
        return self.stop_flag_ref()

    def _build_system_prompt(self) -> str:
        """
        构建完整 system prompt（稳定前缀 + 动态注入）。
        参考 Claude Code 的 fetchSystemPromptParts：
        - 稳定部分：AGENTIC_SYSTEM_PROMPT（工具使用规则）
        - 版本信息：version_info（Blender 版本，每个 Blender 进程不变）
        - 用户记忆：project_context（类似 CLAUDE.md，用户手动维护）
        - Session Memory：上次操作记录（类似 Claude Code extractMemories）
        - 动态 few-shot：examples_context（按目标匹配，轻量）
        """
        cache_key = f"system_prompt:{self.model_id}:{hash(self.project_context + self.version_info)}"
        cached = SystemPromptCache.get(cache_key)
        if cached:
            return cached + self.examples_context

        base = AGENTIC_SYSTEM_PROMPT
        if self.version_info:
            base = base + self.version_info
        if self.project_context:
            base = base + self.project_context

        # 注入 Session Memory（上次操作记录，轻量版）
        session_mem = self._load_session_memory_summary()
        if session_mem:
            base = base + session_mem

        SystemPromptCache.set(cache_key, base)
        return base + self.examples_context

    def _load_session_memory_summary(self) -> str:
        """
        读取 session_memory.md 的最近记录（最多 3 条），
        作为"上次我做过什么"的快速参考注入 system prompt。
        对应 Claude Code 的 relevant memory recall。
        """
        try:
            import os
            addon_dir = os.path.dirname(os.path.realpath(__file__))
            memory_path = os.path.join(addon_dir, "session_memory.md")
            if not os.path.exists(memory_path):
                return ""
            with open(memory_path, "r", encoding="utf-8") as f:
                content = f.read()
            if not content.strip():
                return ""
            # 提取最近 3 条记录（按 ## 分割）
            sections = [s.strip() for s in content.split("\n## ") if s.strip()]
            recent = sections[-3:]  # 取最近 3 条
            if not recent:
                return ""
            summary = "\n\n## 历史操作记录（最近 3 次，供参考）\n"
            for sec in recent:
                # 只取前 4 行（目标 + 前几步）
                lines = sec.split("\n")[:5]
                summary += "\n### " + "\n".join(lines) + "\n"
            return summary
        except Exception:
            return ""

    def _call_model(self) -> tuple:
        """调用模型，返回 (tool_calls, assistant_text, finish_reason, raw_response)"""
        system_prompt = self._build_system_prompt()
        if self._use_anthropic:
            resp = _call_with_tools_anthropic(
                self.base_url, self.api_key, self.model_id,
                system_prompt, self.messages,
                BLENDER_TOOLS_ANTHROPIC,
                timeout=self.timeout, max_tokens=self.max_tokens,
            )
            tool_calls, text, finish = _parse_tool_calls_anthropic(resp)
            return tool_calls, text, finish, resp
        else:
            resp = _call_with_tools_openai(
                self.base_url, self.api_key, self.model_id,
                system_prompt, self.messages,
                BLENDER_TOOLS,
                timeout=self.timeout, max_tokens=self.max_tokens,
            )
            tool_calls, text, finish = _parse_tool_calls_openai(resp)
            return tool_calls, text, finish, resp

    def _update_token_stats(self, raw_response: dict):
        """从 API 响应中提取并累计 token 用量"""
        try:
            usage = raw_response.get("usage", {})
            # OpenAI 格式
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            # Anthropic 格式
            if not pt:
                pt = usage.get("input_tokens", 0)
            if not ct:
                ct = usage.get("output_tokens", 0)
            self.total_prompt_tokens += pt
            self.total_completion_tokens += ct
        except Exception:
            pass

    def _estimate_messages_chars(self) -> int:
        """粗略估算消息历史的字符数（用于 context 裁剪判断）"""
        total = 0
        for msg in self.messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += len(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        total += len(block.get("text", ""))
                        # base64 图像很大，但已经在消息里了，也要算
                        src = block.get("source", {})
                        total += len(src.get("data", "")) // 2  # base64 实际体积
                        url = block.get("image_url", {})
                        total += len(url.get("url", "")) // 2
        return total

    def _trim_messages_if_needed(self):
        """
        Context 自动裁剪（对标 Claude Code 的 autocompact）。
        当消息历史过大时，把旧的 tool_result 内容截断为摘要，保留最新几轮完整。

        策略：
        1. 保留最新 6 条消息完整（最近 3 轮 user/assistant 对）
        2. 对更旧的 tool_result，截断为前 TOOL_RESULT_KEEP_CHARS 字符 + "[已截断]"
        3. 对截图结果，直接替换为文字描述（base64 太大）
        """
        if len(self.messages) < 8:
            return

        chars = self._estimate_messages_chars()
        if chars < self.CONTEXT_TRIM_THRESHOLD:
            return

        self.trim_count += 1
        self._log(f"  ✂ Context 裁剪 #{self.trim_count}（{chars//1000}k chars → 目标 {self.CONTEXT_TRIM_TARGET//1000}k）")

        # 保留最新 6 条消息不动，对之前的消息做裁剪
        keep_tail = 6
        trim_range = self.messages[:-keep_tail] if len(self.messages) > keep_tail else []

        for i, msg in enumerate(trim_range):
            role = msg.get("role", "")
            content = msg.get("content", "")

            # 裁剪 tool_result（OpenAI: role=tool；Anthropic: role=user with tool_result blocks）
            if role == "tool" and isinstance(content, str):
                if len(content) > self.TOOL_RESULT_KEEP_CHARS:
                    if "__SCREENSHOT_BASE64__:" in content:
                        trim_range[i] = {**msg, "content": "[截图已清除以节省上下文]"}
                    else:
                        trim_range[i] = {
                            **msg,
                            "content": content[:self.TOOL_RESULT_KEEP_CHARS] + f"\n...[内容已截断，原长 {len(content)} 字符]"
                        }

            elif role == "user" and isinstance(content, list):
                # Anthropic tool_result blocks
                new_blocks = []
                changed = False
                for block in content:
                    if block.get("type") == "tool_result":
                        bc = block.get("content", "")
                        if isinstance(bc, str) and len(bc) > self.TOOL_RESULT_KEEP_CHARS:
                            new_blocks.append({**block, "content": bc[:self.TOOL_RESULT_KEEP_CHARS] + "\n...[已截断]"})
                            changed = True
                        elif isinstance(bc, list):
                            # 含图像的 tool_result，移除图像块
                            new_bc = [b for b in bc if b.get("type") != "image"]
                            if len(new_bc) != len(bc):
                                new_blocks.append({**block, "content": new_bc or "[截图已清除]"})
                                changed = True
                            else:
                                new_blocks.append(block)
                        else:
                            new_blocks.append(block)
                    else:
                        new_blocks.append(block)
                if changed:
                    trim_range[i] = {**msg, "content": new_blocks}

            # 裁剪 OpenAI tool role 含图像的 content list
            elif role == "tool" and isinstance(content, list):
                new_blocks = [b for b in content if not (b.get("type") == "image_url")]
                if len(new_blocks) != len(content):
                    trim_range[i] = {**msg, "content": new_blocks or "[截图已清除]"}

        self.messages = trim_range + self.messages[-keep_tail:]

        new_chars = self._estimate_messages_chars()
        self._log(f"  ✂ 裁剪后: {new_chars//1000}k chars")

    def _check_token_budget(self) -> str:
        """
        Token Budget 守卫（对标 Claude Code 的 checkTokenBudget）。
        返回应向模型注入的提示字符串（空字符串 = 无需注入）。
        """
        total = self.total_prompt_tokens + self.total_completion_tokens
        if total == 0:
            return ""

        # 粗略估算：用消息历史字符数 / 4 当作当前 prompt tokens
        estimated_next = self._estimate_messages_chars() // 4

        ratio = estimated_next / max(self.max_tokens, 4096)

        if ratio >= self.TOKEN_BUDGET_CRITICAL and not self.budget_warned:
            self.budget_warned = True
            self._log(f"  ⚠ Token 预算临界（估算 {estimated_next} tokens，上限 {self.max_tokens}）")
            return (
                "\n\n[系统提示] 上下文已接近 token 上限。"
                "请立即：1) 用 verify_scene 做最终验证 2) 如果目标已完成就结束，不要再做新操作。"
            )
        elif ratio >= self.TOKEN_BUDGET_WARNING and not self.budget_warned:
            self._log(f"  ℹ Token 预算警告（估算 {estimated_next} tokens）")
            return (
                "\n\n[系统提示] 上下文较大，请尽快完成当前目标并做最终验证，避免超出限制。"
            )
        return ""

    def _save_session_memory(self, goal: str, success: bool):
        """
        Session Memory（对标 Claude Code 的 extractMemories + session memory）。
        Loop 完成后，把成功执行的代码操作提炼为摘要，写入 session_memory.md。
        """
        try:
            import os
            addon_dir = os.path.dirname(os.path.realpath(__file__))
            memory_path = os.path.join(addon_dir, "session_memory.md")

            # 提取所有 execute_code 调用的描述
            executed_steps = []
            for msg in self.messages:
                role = msg.get("role", "")
                content = msg.get("content", [])

                if role == "assistant":
                    if isinstance(content, list):
                        # Anthropic 格式：content 是 blocks
                        for block in content:
                            if block.get("type") == "tool_use" and block.get("name") == "execute_code":
                                desc = block.get("input", {}).get("description", "")
                                if desc:
                                    executed_steps.append(f"- {desc}")
                    elif isinstance(content, str):
                        pass
                    # OpenAI 格式：tool_calls 在 message 顶层
                    for tc in msg.get("tool_calls", []) or []:
                        func = tc.get("function", {})
                        if func.get("name") == "execute_code":
                            try:
                                args = json.loads(func.get("arguments", "{}"))
                                desc = args.get("description", "")
                                if desc:
                                    executed_steps.append(f"- {desc}")
                            except Exception:
                                pass

            if not executed_steps:
                return

            from datetime import datetime
            entry = f"\n\n## {datetime.now().strftime('%Y-%m-%d %H:%M')} — {'✅ 成功' if success else '⚠ 未完成'}\n"
            entry += f"**目标**: {goal}\n"
            entry += f"**执行步骤** ({len(executed_steps)} 步):\n"
            entry += "\n".join(executed_steps[:15]) + "\n"
            entry += f"**轮次**: {self.turn_count} | **Token**: {self.total_prompt_tokens + self.total_completion_tokens}\n"

            with open(memory_path, "a", encoding="utf-8") as f:
                f.write(entry)
            print(f"[SessionMemory] 已记录到 {memory_path}")
        except Exception as e:
            print(f"[SessionMemory] 写入失败: {e}")

    def _add_assistant_message(self, text: str, tool_calls: list, raw_response: dict):
        """将 assistant 消息加入历史"""
        if self._use_anthropic:
            raw_content = raw_response.get("content", [])
            self.messages.append(
                _build_assistant_message_anthropic(text, tool_calls, raw_content)
            )
        else:
            self.messages.append(
                _build_assistant_message_openai(text, tool_calls)
            )

    def _add_tool_results(self, tool_calls: list, results: list):
        """
        将工具结果加入消息历史。
        特殊处理：截图结果（__SCREENSHOT_BASE64__:...）转换为图像 content block，
        其他工具结果作为文本。
        """
        if self._use_anthropic:
            content = []
            for tc, result in zip(tool_calls, results):
                if result.startswith("__SCREENSHOT_BASE64__:"):
                    b64 = result[len("__SCREENSHOT_BASE64__:"):]
                    # Anthropic tool_result with image
                    content.append({
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": [
                            {"type": "text", "text": "视口截图如下："},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": b64,
                                },
                            },
                        ],
                    })
                else:
                    content.append({
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": result,
                    })
            self.messages.append({"role": "user", "content": content})
        else:
            # OpenAI 格式：截图 tool_result 使用 image_url content type
            for tc, result in zip(tool_calls, results):
                if result.startswith("__SCREENSHOT_BASE64__:"):
                    b64 = result[len("__SCREENSHOT_BASE64__:"):]
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": [
                            {"type": "text", "text": "视口截图如下（可直接观察场景视觉效果）："},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}",
                                    "detail": "low",  # 节省 token
                                },
                            },
                        ],
                    })
                else:
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    })

    def run(self, goal: str):
        """主循环入口"""
        try:
            self._log(f"🤖 Agentic Loop 启动 | 目标: {goal}", "starting")
            self._log("─" * 40)

            # 初始用户消息
            self.messages = [
                {"role": "user", "content": f"请帮我完成以下 Blender 操作目标：\n\n{goal}"}
            ]

            while self.turn_count < self.MAX_TURNS:
                if self._stopped():
                    raise InterruptedError("用户停止")

                self.turn_count += 1
                self._log(f"◆ Turn {self.turn_count}/{self.MAX_TURNS}", "running")

                # ── 1. Context 自动裁剪（对标 autocompact）──
                self._trim_messages_if_needed()

                # ── 2. Token Budget 守卫（对标 checkTokenBudget）──
                budget_nudge = self._check_token_budget()
                if budget_nudge:
                    # 把 nudge 注入为下一个 user 消息
                    self.messages.append({"role": "user", "content": budget_nudge})

                # ── 3. 调用模型 ──
                try:
                    tool_calls, assistant_text, finish_reason, raw_resp = self._call_model()
                    self.consecutive_errors = 0
                except urllib.error.URLError as e:
                    self.consecutive_errors += 1
                    self._log(f"  ⚠ 网络错误 ({self.consecutive_errors}/{self.MAX_CONSECUTIVE_ERRORS}): {e}")
                    if self.consecutive_errors >= self.MAX_CONSECUTIVE_ERRORS:
                        raise RuntimeError(f"网络连续失败 {self.MAX_CONSECUTIVE_ERRORS} 次: {e}")
                    import time
                    time.sleep(2)
                    continue
                except Exception as e:
                    self.consecutive_errors += 1
                    self._log(f"  ⚠ 调用模型出错 ({self.consecutive_errors}/{self.MAX_CONSECUTIVE_ERRORS}): {e}")
                    if self.consecutive_errors >= self.MAX_CONSECUTIVE_ERRORS:
                        raise
                    import time
                    time.sleep(1)
                    continue

                # ── 统计 token（用于 budget 守卫）──
                self._update_token_stats(raw_resp)

                # ── 有文本输出时记录 ──
                if assistant_text and assistant_text.strip():
                    self._log(f"  💬 {assistant_text[:200].strip()}")

                # ── 没有工具调用：模型认为完成了 ──
                if not tool_calls:
                    self._add_assistant_message(assistant_text, [], raw_resp)
                    if finish_reason in ("stop", "end_turn", "max_tokens"):
                        self._log(f"  ✅ 模型完成（{finish_reason}）")
                        break
                    else:
                        # 意外停止，继续
                        self._log(f"  ⚠ 意外停止原因: {finish_reason}，继续...")
                        self.messages.append({
                            "role": "user",
                            "content": "请继续完成目标，如已完成请做最终验证。"
                        })
                        continue

                # ── 有工具调用：执行每个工具 ──
                self._add_assistant_message(assistant_text, tool_calls, raw_resp)

                results = []
                for tc in tool_calls:
                    if self._stopped():
                        raise InterruptedError("用户停止")

                    tool_name = tc["name"]
                    tool_input = tc["input"]

                    # 日志：显示工具调用
                    if tool_name == "execute_code":
                        desc = tool_input.get("description", "")
                        code_preview = tool_input.get("code", "")[:60].replace("\n", " ")
                        self._log(f"  🔧 execute_code: {desc or code_preview}...")
                    elif tool_name == "get_scene_context":
                        self._log("  🔍 get_scene_context")
                    elif tool_name == "get_object_info":
                        self._log(f"  🔍 get_object_info: {tool_input.get('name', '?')}")
                    elif tool_name == "verify_scene":
                        self._log(f"  ✔ verify_scene ({len(tool_input.get('expectations', []))} 项)")
                    elif tool_name == "get_viewport_screenshot":
                        focus = tool_input.get("focus_objects", True)
                        self._log(f"  📸 截图{'(聚焦)' if focus else ''}")
                    else:
                        self._log(f"  🔧 {tool_name}")

                    # 执行工具
                    try:
                        result = self.tool_executor.execute_tool(
                            tool_name, tool_input, self._stopped
                        )
                    except Exception as e:
                        result = f"[工具执行异常] {type(e).__name__}: {e}"

                    results.append(result)

                    # 日志：显示结果概要（截图特殊处理）
                    if result.startswith("__SCREENSHOT_BASE64__:"):
                        b64_len = len(result) - len("__SCREENSHOT_BASE64__:")
                        kb = b64_len * 3 // 4 // 1024
                        self._log(f"    ↳ ✓ 截图成功 (~{kb}KB)，已发送给模型")
                    else:
                        result_preview = result[:100].replace("\n", " ") if result else ""
                        if "[失败]" in result or "[错误]" in result or "[截图]" in result:
                            self._log(f"    ↳ ⚠ {result_preview}")
                        else:
                            self._log(f"    ↳ ✓ {result_preview}")

                # ── 将工具结果加回消息历史 ──
                self._add_tool_results(tool_calls, results)

            else:
                # 达到最大 turn 数
                self._log(f"  ⚠ 已达最大轮次 {self.MAX_TURNS}，强制结束")

            self._log("─" * 40)
            total_tok = self.total_prompt_tokens + self.total_completion_tokens
            if total_tok > 0:
                self._log(f"  📊 总 token: {total_tok} (prompt:{self.total_prompt_tokens} + completion:{self.total_completion_tokens})")
            if self.trim_count > 0:
                self._log(f"  ✂ 触发 Context 裁剪: {self.trim_count} 次")
            self._log("✅ Agentic Loop 完成", "done")

            # Session Memory：提炼本次操作摘要（异步，不阻塞结果）
            import threading
            threading.Thread(
                target=self._save_session_memory,
                args=(goal, True),
                daemon=True
            ).start()

            self.result_queue.put({
                "success": True,
                "turns": self.turn_count,
                "total_tokens": total_tok,
            })

        except InterruptedError as e:
            self._log(f"⏹ 已停止: {e}", "stopped")
            self.result_queue.put({"success": False, "stopped": True})
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self._log(f"❌ AgentLoop 异常: {e}", "error")
            self._log(f"  {tb.strip().split(chr(10))[-1]}")
            self.result_queue.put({"success": False, "error": str(e)})
