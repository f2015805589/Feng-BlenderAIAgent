# ------------------------------------------------------------
#  Blender AI Agent – Cursor 风格智能体 (异步实时版)
# ------------------------------------------------------------
#  流程: 目标 → RAG(场景上下文) → 规划 → 执行 → 验证 → 自动修正
#  特性: 线程异步执行 + Timer 实时刷新 UI + 示例库 + 会话管理
# ------------------------------------------------------------

bl_info = {
    "name": "峰 の AI Agent",
    "author": "姺峰",
    "version": (2, 3, 0),
    "blender": (4, 2, 0),
    "location": "3D View > N Panel > AI Agent",
    "description": "Blender AI Agent：Agent / Plan / Ask 三模式 + 示例库 + 多会话",
    "category": "Object",
}

import bpy
import json
import re
import ssl
import sys
import base64
import tempfile
import os
import urllib.request
import urllib.error
import threading
import queue
from bpy.props import StringProperty, BoolProperty, IntProperty, EnumProperty

from .mcp_tools import MinimalCodeExecutor, BlenderRAG, BlenderVerifier, BlenderMCP
from .examples_manager import OperationRecorder, ExamplesLibrary, ProjectContext, BlenderVersionInfo
from .session_manager import Session, SessionManager
from .agent_loop import AgentLoopEngine
from .local_cache import (
    SceneContextCache, PlanCache, ResponseCache, SystemPromptCache,
    get_all_stats as _cache_get_all_stats,
    clear_all_caches as _cache_clear_all,
    clear_expired as _cache_clear_expired,
)


# ------------------------------------------------------------
#  全局状态 (现在从会话获取)
# ------------------------------------------------------------

_agent_state = {
    "logs": [],
    "phase": "idle",
    "plan": None,
    "success": None,
    "running": False,
    "stop_requested": False,
    "pending_code": None,  # Ask模式：待确认的代码
    "pending_step": None,  # Ask模式：待确认的步骤信息
    "pending_alternatives": None,  # 待选方案列表
}

_log_queue = queue.Queue()
_result_queue = queue.Queue()
_exec_done_event = threading.Event()
_exec_result = {"logs": [], "status": ""}

# 截图验证共享状态
_screenshot_done_event = threading.Event()
_screenshot_result = {"image_base64": "", "error": ""}

# 方案选择共享状态
_plan_select_event = threading.Event()
_plan_select_result = {"index": -1}

# Ask 模式代码确认共享状态
_code_confirm_event = threading.Event()
_code_confirm_result = {"action": ""}  # "confirm" / "skip"

# 用户附加的参考图片列表 [{"path": str, "base64": str, "name": str}, ...]
_attached_images = []


def _image_file_to_base64(filepath: str) -> str:
    """将图片文件转为 base64 编码"""
    try:
        with open(filepath, 'rb') as f:
            return base64.b64encode(f.read()).decode('ascii')
    except Exception as e:
        print(f"[Image] 读取图片失败: {e}")
        return ""


def _capture_viewport_screenshot() -> str:
    """在主线程中截取视口截图，返回 base64 编码的 PNG 图片"""
    try:
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"ai_agent_screenshot_{os.getpid()}.png")

        # 查找 3D 视口区域
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    # 使用 offscreen render 截取视口
                    for space in area.spaces:
                        if space.type == 'VIEW_3D':
                            # 使用 bpy.ops 截图（需要正确的上下文覆盖）
                            override = bpy.context.copy()
                            override['window'] = window
                            override['area'] = area
                            override['region'] = [r for r in area.regions if r.type == 'WINDOW'][0]
                            override['space_data'] = space

                            with bpy.context.temp_override(**override):
                                bpy.ops.screen.screenshot_area(filepath=temp_path)

                            if os.path.exists(temp_path):
                                with open(temp_path, 'rb') as f:
                                    image_data = f.read()
                                os.remove(temp_path)
                                return base64.b64encode(image_data).decode('ascii')

        return ""
    except Exception as e:
        print(f"[Screenshot] 截图失败: {e}")
        return ""


def _get_current_session():
    """获取当前会话"""
    return SessionManager.get_current()


def _sync_state_to_session():
    """将运行状态同步到当前会话"""
    session = _get_current_session()
    session.logs = _agent_state["logs"].copy()
    session.plan = _agent_state["plan"]
    session.phase = _agent_state["phase"]
    session.success = _agent_state["success"]


def _sync_session_to_state():
    """从当前会话恢复状态"""
    global _agent_state
    session = _get_current_session()
    _agent_state["logs"] = session.logs.copy()
    _agent_state["plan"] = session.plan
    _agent_state["phase"] = session.phase
    _agent_state["success"] = session.success


# ------------------------------------------------------------
#  Token 统计
# ------------------------------------------------------------

import hashlib
import re as regex

# 旧版内存缓存已由 local_cache.py 的磁盘缓存替代
# 保留 _global_cache 引用供旧代码兼容（不再使用）
_global_cache = {}
_cache_max_size = 200


def _extract_keywords(text: str) -> set:
    """提取文本中的关键词（供 token 统计显示使用）"""
    text = text.lower()
    english_words = set(regex.findall(r'[a-z]+', text))
    chinese_chars = regex.findall(r'[\u4e00-\u9fff]+', text)
    chinese_keywords = set()
    for chars in chinese_chars:
        chinese_keywords.add(chars)
        for i in range(len(chars) - 1):
            chinese_keywords.add(chars[i:i+2])
    numbers = set(regex.findall(r'\d+\.?\d*', text))
    return english_words | chinese_keywords | numbers


def _calculate_similarity(keywords1: set, keywords2: set) -> float:
    if not keywords1 or not keywords2:
        return 0.0
    intersection = len(keywords1 & keywords2)
    union = len(keywords1 | keywords2)
    return intersection / union if union > 0 else 0.0


def _get_cache_key(system_prompt: str, user_prompt: str, model_id: str) -> str:
    content = f"{model_id}:{system_prompt}:{user_prompt}"
    return hashlib.md5(content.encode()).hexdigest()


def _find_similar_cache(user_prompt: str, model_id: str, cache_dict: dict, threshold: float = 0.7):
    """已弃用：相似度 LLM response 缓存不安全，仅保留供旧代码调用"""
    return None, 0


def _get_session_stats():
    return _get_current_session().token_stats


def _get_cache_hit_rate() -> float:
    stats = _get_session_stats()
    total = stats["cache_hits"] + stats["cache_misses"]
    if total == 0:
        return 0.0
    return stats["cache_hits"] / total * 100


def reset_token_stats():
    global _global_cache
    session = _get_current_session()
    session.token_stats = {
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_tokens": 0,
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "similar_hits": 0,
    }
    _global_cache = {}
    session.save()


# ------------------------------------------------------------
#  HTTP 请求 (带缓存和统计)
# ------------------------------------------------------------

def _post_chat(base_url, api_key, model_id, system_prompt, user_prompt, timeout=120, use_cache=True, max_tokens=16384, provider="custom"):
    """发送请求到 LLM，使用 ResponseCache 做精确磁盘缓存。
    注意：缓存键基于 system_prompt + user_prompt 的哈希，完全相同才命中。
    不做相似度 response 缓存（相似 goal 的计划复用由 PlanCache 负责）。
    """
    global _global_cache
    session = _get_current_session()
    stats = session.token_stats

    # 检查缓存开关（新版默认开启）
    try:
        cache_enabled = use_cache and bpy.context.window_manager.ai_agent.enable_local_cache
    except Exception:
        cache_enabled = True  # 默认开启

    # ── 精确磁盘缓存查找 ──
    cache_key = None
    if cache_enabled:
        cache_key = ResponseCache.make_key(model_id, system_prompt, user_prompt)
        cached_resp = ResponseCache.get(cache_key)
        if cached_resp is not None:
            stats["cache_hits"] = stats.get("cache_hits", 0) + 1
            return cached_resp

    stats["cache_misses"] = stats.get("cache_misses", 0) + 1
    stats["total_requests"] = stats.get("total_requests", 0) + 1

    # ── 构建 API URL ──
    url = _build_api_url(provider, base_url)

    # ── 检查是否使用 Anthropic 原生格式 ──
    provider_config = API_PROVIDERS.get(provider, {})
    use_anthropic = provider_config.get("use_anthropic_format", False)

    if use_anthropic:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        body = {
            "model": model_id,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
        }
    else:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://blender-ai-agent",
            "X-Title": "Blender AI Agent",
        }
        body = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        resp_text = resp.read().decode("utf-8")

    # ── 解析 token 统计 + 写入磁盘缓存 ──
    total_tokens = 0
    try:
        js = json.loads(resp_text)
        if "usage" in js:
            usage = js["usage"]
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

            cache_creation = usage.get("cache_creation_input_tokens", 0)
            cache_read = usage.get("cache_read_input_tokens", 0)

            stats["total_prompt_tokens"] = stats.get("total_prompt_tokens", 0) + prompt_tokens
            stats["total_completion_tokens"] = stats.get("total_completion_tokens", 0) + completion_tokens
            stats["total_tokens"] = stats.get("total_tokens", 0) + total_tokens
            stats["api_cache_creation"] = stats.get("api_cache_creation", 0) + cache_creation
            stats["api_cache_read"] = stats.get("api_cache_read", 0) + cache_read
            if cache_read > 0:
                stats["api_cache_hits"] = stats.get("api_cache_hits", 0) + 1
                print(f"[Tokens] {prompt_tokens}+{completion_tokens}={total_tokens} (API缓存读:{cache_read}), 累计: {stats['total_tokens']}")
            else:
                print(f"[Tokens] {prompt_tokens}+{completion_tokens}={total_tokens}, 累计: {stats['total_tokens']}")

        # ── 写入磁盘缓存（仅精确匹配，不做相似度） ──
        if cache_enabled and cache_key:
            ResponseCache.set(cache_key, resp_text, total_tokens)

    except Exception:
        pass

    return resp_text


def _post_chat_with_image(base_url, api_key, model_id, system_prompt, user_text, image_base64, timeout=120, max_tokens=4096, provider="custom"):
    """发送带图片的请求到 LLM（用于截图验证，不走缓存）"""
    return _post_chat_with_images(base_url, api_key, model_id, system_prompt, user_text,
                                  [image_base64], timeout=timeout, max_tokens=max_tokens, provider=provider)


def _post_chat_with_images(base_url, api_key, model_id, system_prompt, user_text, images_base64, timeout=120, max_tokens=4096, provider="custom"):
    """发送带多张图片的请求到 LLM（支持多种 API 格式，不走缓存）"""
    session = _get_current_session()
    stats = session.token_stats
    stats["total_requests"] += 1

    # 构建 API URL
    url = _build_api_url(provider, base_url)

    # 检查是否使用 Anthropic 原生格式
    provider_config = API_PROVIDERS.get(provider, {})
    use_anthropic = provider_config.get("use_anthropic_format", False)

    if use_anthropic:
        # Anthropic Claude 原生 API 格式（带图片）
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        # 构建带图片的 content
        user_content = [{"type": "text", "text": user_text}]
        for img_b64 in images_base64:
            if img_b64:
                user_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    },
                })
        body = {
            "model": model_id,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
        }
    else:
        # OpenAI 兼容格式
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://blender-ai-agent",
            "X-Title": "Blender AI Agent",
        }
        # 构建带图片的 user message (OpenAI Vision API 格式)
        user_content = [{"type": "text", "text": user_text}]
        for img_b64 in images_base64:
            if img_b64:
                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}",
                        "detail": "low",
                    },
                })
        body = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        resp_text = resp.read().decode("utf-8")

    # 统计 token
    try:
        js = json.loads(resp_text)
        if "usage" in js:
            usage = js["usage"]
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total = usage.get("total_tokens", prompt_tokens + completion_tokens)
            stats["total_prompt_tokens"] += prompt_tokens
            stats["total_completion_tokens"] += completion_tokens
            stats["total_tokens"] += total
            print(f"[Tokens][截图验证] 本次: {prompt_tokens}+{completion_tokens}={total}, 累计: {stats['total_tokens']}")
    except Exception:
        pass

    return resp_text


def _extract_content(resp_text: str) -> str:
    """从 API 响应中提取内容（支持 OpenAI 和 Anthropic 格式）"""
    try:
        js = json.loads(resp_text)
        # OpenAI 格式
        if "choices" in js:
            for c in js["choices"]:
                if "message" in c and "content" in c["message"]:
                    return c["message"]["content"]
                if "text" in c:
                    return c["text"]
        # Anthropic 格式
        if "content" in js:
            content = js["content"]
            if isinstance(content, list):
                texts = [block.get("text", "") for block in content if block.get("type") == "text"]
                return "\n".join(texts)
            elif isinstance(content, str):
                return content
    except Exception:
        pass
    return resp_text


def _extract_python_code(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"```(?:python)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m[0].strip()
    lines, in_code = [], False
    for line in text.split('\n'):
        s = line.strip()
        if any(k in s for k in ['import', 'def ', 'class ', 'bpy.', 'C.', 'D.', 'O.']):
            in_code = True
        if in_code and s and not s.startswith('```'):
            lines.append(s)
    return '\n'.join(lines) if lines else text


def _extract_json(text: str) -> dict:
    m = re.findall(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m[0])
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return {}


# ------------------------------------------------------------
#  Agent 提示词
# ------------------------------------------------------------

PLAN_SYSTEM_PROMPT = """你是一个 Blender 3D 操作规划专家。用户会给你一个目标和当前场景状态。
你需要输出一个 JSON 格式的执行计划。

{mcp_tools}

## 规划原则
1. 每个步骤应该是原子操作：一步只做一件事（创建一个物体 / 设置一个材质 / 添加一段动画）
2. 步骤按依赖排序：先创建物体 → 再设置材质 → 再添加修改器 → 最后做动画
3. 在 description 和 code_hint 中使用具体的物体名称，方便后续步骤引用
4. 如果需要删除默认物体（如 Cube），放在第一步
5. 复杂建模拆分为：基础形状 → 修改器/编辑 → 材质 → 灯光/相机 → 动画

## 多方案规划
- 如果目标简单明确（如"添加一个球"），只需输出 1 个方案
- 如果目标复杂或有多种实现路线（如"做一个角色"、"创建一个场景"），请输出 2-3 个不同方案供用户选择
- 每个方案应有不同的风格/复杂度/实现思路

请严格按以下 JSON 格式输出（不要输出其他内容）：
```json
{{
  "analysis": "对目标的简要分析",
  "alternatives": [
    {{
      "name": "方案名称（简短）",
      "description": "方案描述（说明风格/思路/复杂度）",
      "steps": [
        {{"id": 1, "description": "步骤描述（包含具体物体名）", "code_hint": "需要用到的API和关键参数"}},
        {{"id": 2, "description": "步骤描述", "code_hint": "需要用到的API和关键参数"}}
      ],
      "verification": [
        {{"type": "object_exists", "name": "物体名"}},
        {{"type": "property", "name": "物体名", "prop": "location", "value": [0,0,0]}}
      ]
    }}
  ]
}}
```
verification 支持的 type: object_exists, object_not_exists, property, object_count
注意: alternatives 数组至少包含 1 个方案，复杂任务建议 2-3 个"""

EXEC_SYSTEM_PROMPT = """你是一个 Blender Python 代码生成专家。根据给定的步骤描述、场景上下文和已完成步骤的历史，生成可直接执行的代码。

## 视觉上下文
- 你可能会收到当前视口截图和上一步执行后的截图，请参考实际视觉效果来生成更准确的代码
- 如果截图中显示物体位置/大小/颜色与预期不符，请在代码中修正

## 场景查询
- 你已获得场景上下文文本，包含所有物体的基本信息
- 如果需要某个物体的详细信息（精确包围盒、材质节点参数等），可以在代码中用 bpy.data.objects['名称'] 直接访问

## 可用环境
以下模块已预导入，可直接使用：
- `bpy`, `C`(=bpy.context), `D`(=bpy.data), `O`(=bpy.ops)
- `math`, `random`, `json`, `colorsys`, `os`
- `bmesh`
- `mathutils`, `Vector`, `Matrix`, `Euler`, `Quaternion`, `Color`
- `log(msg)` — 输出执行信息
- 你也可以使用 `import` 导入其他模块

## Blender 上下文关键规则
1. 创建物体前先取消全选：
   bpy.ops.object.select_all(action='DESELECT')

2. 创建物体后，它自动成为 active_object，立即用变量保存引用：
   bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
   obj = bpy.context.active_object
   obj.name = "MyCube"

3. 操作已有物体前，必须选中并设为活动：
   obj = bpy.data.objects['Name']
   bpy.ops.object.select_all(action='DESELECT')
   obj.select_set(True)
   bpy.context.view_layer.objects.active = obj

4. 模式切换前确保在 OBJECT 模式：
   if bpy.context.mode != 'OBJECT':
       bpy.ops.object.mode_set(mode='OBJECT')

5. 编辑模式操作（bmesh 或 bpy.ops.mesh.*）需要先进入 EDIT 模式：
   bpy.ops.object.mode_set(mode='EDIT')
   # ... 编辑操作 ...
   bpy.ops.object.mode_set(mode='OBJECT')

## 材质 & 着色器节点
```python
mat = bpy.data.materials.new(name="MyMaterial")
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links
nodes.clear()

output = nodes.new('ShaderNodeOutputMaterial')
output.location = (300, 0)
bsdf = nodes.new('ShaderNodeBsdfPrincipled')
bsdf.location = (0, 0)
bsdf.inputs['Base Color'].default_value = (0.8, 0.1, 0.1, 1.0)
bsdf.inputs['Metallic'].default_value = 0.5
bsdf.inputs['Roughness'].default_value = 0.3
links.new(bsdf.outputs['BSDF'], output.inputs['Surface'])

obj.data.materials.append(mat)
```

玻璃材质：Transmission=1.0, Roughness=0.0, IOR=1.45
金属材质：Metallic=1.0, Roughness=0.2-0.4
发光材质：用 Emission Strength > 0 或单独 Emission 节点

纹理贴图：
```python
tex = nodes.new('ShaderNodeTexImage')
tex.image = bpy.data.images.load("/path/to/image.png")
links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
```

程序化纹理（噪波/砖墙等）：
```python
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs['Scale'].default_value = 5.0
color_ramp = nodes.new('ShaderNodeValToRGB')
links.new(noise.outputs['Fac'], color_ramp.inputs['Fac'])
links.new(color_ramp.outputs['Color'], bsdf.inputs['Base Color'])
```

## 动画关键帧
```python
obj = bpy.data.objects['Name']
obj.location = (0, 0, 0)
obj.keyframe_insert(data_path="location", frame=1)
obj.location = (5, 0, 3)
obj.keyframe_insert(data_path="location", frame=60)

# 设置插值类型
if obj.animation_data and obj.animation_data.action:
    for fc in obj.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'BEZIER'  # 或 'LINEAR', 'CONSTANT'
```

旋转动画用 rotation_euler，缩放用 scale，材质属性也可以关键帧。

## bmesh 自定义几何体
```python
import bmesh
mesh = bpy.data.meshes.new("MyMesh")
bm = bmesh.new()
v1 = bm.verts.new((0, 0, 0))
v2 = bm.verts.new((1, 0, 0))
v3 = bm.verts.new((0, 1, 0))
bm.faces.new((v1, v2, v3))
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new("MyObject", mesh)
bpy.context.collection.objects.link(obj)
```

## 修改器
```python
mod = obj.modifiers.new(name="Subsurf", type='SUBSURF')
mod.levels = 2
mod.render_levels = 3
# 应用修改器（可选）
bpy.context.view_layer.objects.active = obj
bpy.ops.object.modifier_apply(modifier=mod.name)
```

常用修改器：SUBSURF, MIRROR, ARRAY, BEVEL, SOLIDIFY, BOOLEAN, ARMATURE, CURVE, SHRINKWRAP

## 常见陷阱
- Blender 可能给物体名加 .001 后缀，创建后立即用 bpy.context.active_object 获取引用
- 旋转用弧度：math.radians(90)，不是度数
- 颜色值范围 0.0-1.0，不是 0-255
- 新建物体必须 link 到集合才会显示：bpy.context.collection.objects.link(obj)
- bpy.ops 操作依赖上下文，确保正确的 active_object 和 mode
- 设置父子关系：child.parent = parent_obj
- 清除变换：bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

只输出 ```python``` 代码块，不要解释。"""

SCREENSHOT_VERIFY_SYSTEM_PROMPT = """你是一个 Blender 3D 场景视觉验证专家。你会收到一张 Blender 视口截图和当前步骤的描述。
请根据截图判断该步骤是否正确执行。

## 检查要点
1. 截图中是否能看到预期的物体/变化？
2. 物体的形状、位置、大小是否合理？
3. 材质/颜色是否正确应用？
4. 是否有明显的视觉错误（穿模、比例失调、位置偏移等）？

请严格按以下 JSON 格式输出：
```json
{{
  "visual_pass": true/false,
  "description": "对截图内容的简要描述",
  "issues": ["视觉问题1", "视觉问题2"],
  "fix_suggestion": "修正建议（如果visual_pass=true则为空字符串）"
}}
```"""


def _format_examples_lightweight(examples: list) -> str:
    """
    将示例格式化为轻量版 few-shot 注入（只含步骤描述，不含代码）。
    用于 Agent 模式 system prompt 注入，节省 token。
    完整版（含代码）仍在 Plan/Ask 模式的 format_examples_for_prompt 中使用。
    """
    if not examples:
        return ""
    lines = ["\n\n## 相关参考示例（仅供步骤规划参考）"]
    for i, ex_info in enumerate(examples, 1):
        ex = ExamplesLibrary.load_example(ex_info["filepath"])
        if not ex:
            continue
        lines.append(f"\n【示例{i}】{ex.get('goal', '')}")
        steps = ex.get("steps", [])
        if steps:
            for s in steps[:6]:  # 最多6步
                desc = s.get("description") or s.get("label") or s.get("operator", "")
                if desc:
                    lines.append(f"  {s.get('step', s.get('id', ''))}: {desc[:60]}")
        elif ex.get("type") == "scene_snapshot":
            scene = ex.get("scene", {})
            objs = scene.get("objects", [])
            if objs:
                obj_names = [f"{o['name']}({o['type']})" for o in objs[:4]]
                lines.append(f"  场景: {', '.join(obj_names)}")
    return "\n".join(lines)


# ------------------------------------------------------------
#  异步 Agent 核心引擎
# ------------------------------------------------------------

class AsyncAgentCore:
    """异步 Agent: 在后台线程运行，通过队列传递日志"""

    def __init__(self, base_url, api_key, model_id, log_queue, result_queue, max_tokens=16384,
                 enable_screenshot_verify=True, provider="custom"):
        self.base_url = base_url
        self.api_key = api_key
        self.model_id = model_id
        self.log_queue = log_queue
        self.result_queue = result_queue
        self.plan = None
        self.phase = "idle"
        self.conversation_history = []  # 步骤间对话历史
        self.max_tokens = max_tokens
        self.enable_screenshot_verify = enable_screenshot_verify
        self.provider = provider

    def _log(self, msg, phase=None):
        if phase:
            self.phase = phase
        self.log_queue.put({"type": "log", "msg": msg, "phase": self.phase})

    def _update_plan(self, plan):
        self.plan = plan
        self.log_queue.put({"type": "plan", "plan": plan})

    def _call_llm(self, system_prompt, user_prompt):
        if _agent_state["stop_requested"]:
            raise InterruptedError("用户停止")
        resp = _post_chat(self.base_url, self.api_key, self.model_id,
                          system_prompt, user_prompt, max_tokens=self.max_tokens,
                          provider=self.provider)
        return _extract_content(resp)

    def _call_llm_with_images(self, system_prompt, user_prompt, images_base64):
        """带多张图片的 LLM 调用"""
        if _agent_state["stop_requested"]:
            raise InterruptedError("用户停止")
        if not images_base64:
            return self._call_llm(system_prompt, user_prompt)
        resp = _post_chat_with_images(self.base_url, self.api_key, self.model_id,
                                      system_prompt, user_prompt, images_base64,
                                      max_tokens=self.max_tokens, provider=self.provider)
        return _extract_content(resp)

    def _execute_code_sync(self, code, step_id, description=""):
        """发送代码到主线程执行，并等待完成，返回 (logs, status)"""
        global _exec_done_event, _exec_result
        _exec_done_event.clear()
        _exec_result["logs"] = []
        _exec_result["status"] = ""

        self.log_queue.put({
            "type": "exec_code",
            "code": code,
            "step_id": step_id,
            "description": description,
        })

        # 等待主线程执行完成（最多 60 秒）
        if not _exec_done_event.wait(timeout=60.0):
            self._log(f"    ⚠ 步骤 {step_id} 执行超时")
            return [], "Timeout"

        return _exec_result["logs"][:], _exec_result["status"]

    def _request_screenshot_sync(self) -> str:
        """请求主线程截取视口截图，返回 base64 编码的图片"""
        global _screenshot_done_event, _screenshot_result
        _screenshot_done_event.clear()
        _screenshot_result["image_base64"] = ""
        _screenshot_result["error"] = ""

        self.log_queue.put({"type": "screenshot"})

        # 等待主线程截图完成（最多 15 秒）
        if not _screenshot_done_event.wait(timeout=15.0):
            self._log("    ⚠ 截图超时")
            return ""

        if _screenshot_result["error"]:
            self._log(f"    ⚠ 截图失败: {_screenshot_result['error']}")
            return ""

        return _screenshot_result["image_base64"]

    def _screenshot_verify(self, step_description: str, goal: str) -> dict:
        """截取视口截图并发送给 LLM 进行视觉验证"""
        if not self.enable_screenshot_verify:
            return {"visual_pass": True, "skipped": True}

        self._log("    📸 截图验证中...")

        # 先聚焦到所有物体，确保截图能拍到内容
        focus_code = (
            "import bpy\n"
            "bpy.ops.object.select_all(action='SELECT')\n"
            "for area in bpy.context.screen.areas:\n"
            "    if area.type == 'VIEW_3D':\n"
            "        with bpy.context.temp_override(area=area, region=area.regions[-1]):\n"
            "            bpy.ops.view3d.view_selected()\n"
            "        break\n"
        )
        self._execute_code_sync(focus_code, "focus_verify", "聚焦物体")
        import time
        time.sleep(0.2)

        image_b64 = self._request_screenshot_sync()
        if not image_b64:
            self._log("    ⚠ 无法获取截图，跳过视觉验证")
            return {"visual_pass": True, "skipped": True}

        try:
            user_text = (
                f"原始目标: {goal}\n"
                f"当前步骤: {step_description}\n\n"
                f"请根据截图判断该步骤是否正确执行。"
            )
            resp = _post_chat_with_image(
                self.base_url, self.api_key, self.model_id,
                SCREENSHOT_VERIFY_SYSTEM_PROMPT, user_text, image_b64,
                max_tokens=2048,
            )
            content = _extract_content(resp)
            result = _extract_json(content)

            if not result:
                self._log("    ⚠ 截图验证返回格式异常，跳过")
                return {"visual_pass": True, "skipped": True}

            passed = result.get("visual_pass", True)
            desc = result.get("description", "")
            issues = result.get("issues", [])

            if passed:
                self._log(f"    📸 视觉验证通过: {desc[:50]}")
            else:
                self._log(f"    📸 视觉验证未通过: {desc[:50]}")
                for issue in issues[:3]:
                    self._log(f"      ⚠ {issue[:60]}")

            return result
        except Exception as e:
            self._log(f"    ⚠ 截图验证异常: {str(e)[:60]}")
            return {"visual_pass": True, "skipped": True, "error": str(e)}

    def _request_plan_select_sync(self, alternatives: list) -> int:
        """请求用户选择方案，返回选中的索引（-1 表示超时/取消）"""
        global _plan_select_event, _plan_select_result
        _plan_select_event.clear()
        _plan_select_result["index"] = -1

        self.log_queue.put({
            "type": "plan_select",
            "alternatives": alternatives,
        })

        # 等待用户选择（最多 5 分钟）
        if not _plan_select_event.wait(timeout=300.0):
            self._log("  ⚠ 方案选择超时，使用第一个方案")
            return 0

        idx = _plan_select_result["index"]
        if idx < 0 or idx >= len(alternatives):
            return 0
        return idx

    def _request_code_confirm_sync(self, code: str, step_id, description: str) -> str:
        """Ask 模式：请求用户确认代码，返回 'confirm' 或 'skip'"""
        global _code_confirm_event, _code_confirm_result
        _code_confirm_event.clear()
        _code_confirm_result["action"] = ""

        self.log_queue.put({
            "type": "code_confirm",
            "code": code,
            "step_id": step_id,
            "description": description,
        })

        # 等待用户确认（最多 5 分钟）
        if not _code_confirm_event.wait(timeout=300.0):
            self._log(f"    ⚠ 步骤 {step_id} 确认超时，跳过")
            return "skip"

        return _code_confirm_result["action"] or "skip"

    def _build_history_text(self) -> str:
        """构建已完成步骤的历史上下文"""
        if not self.conversation_history:
            return ""
        lines = ["\n\n=== 已完成的步骤 ==="]
        for h in self.conversation_history:
            lines.append(f"\n步骤 {h['step_id']}: {h['description']}")
            lines.append(f"代码:\n```python\n{h['code']}\n```")
            lines.append(f"结果: {h['status']}")
            if h['logs']:
                lines.append(f"输出: {'; '.join(h['logs'][:5])}")
        return "\n".join(lines)

    def run(self, goal):
        """在后台线程中运行"""
        try:
            # 判断当前是 Plan 还是 Ask 模式
            try:
                cur_mode = bpy.context.window_manager.ai_agent.run_mode
            except Exception:
                cur_mode = "plan"
            mode_label = "Plan 模式" if cur_mode != "ask" else "Ask 模式"
            self._log(f"🎯 [{mode_label}] {goal}", "starting")
            self._log("=" * 40)


            # Phase 1: RAG — 使用 SceneContextCache 避免重复扫描
            self._log("Phase 1/4 · RAG — 收集场景上下文...", "rag")
            scene_ctx = SceneContextCache.get()
            if scene_ctx is None:
                scene_ctx = BlenderRAG.get_scene_context_text()
                SceneContextCache.set(scene_ctx)
                self._log(f"  场景已扫描: {len(bpy.data.objects)} 个物体")
            else:
                self._log(f"  场景上下文 (缓存): {len(bpy.data.objects)} 个物体")

            if _agent_state["stop_requested"]:
                raise InterruptedError("用户停止")

            # API 检测（如果启用）
            api_prompt = ""
            try:
                prefs = get_api_settings()
                if prefs.enable_api_check:
                    from .examples_manager import BlenderAPIChecker
                    if not BlenderAPIChecker.is_cache_valid():
                        self._log("  📡 正在更新 API 缓存...")
                        success, msg = BlenderAPIChecker.update_api_cache(use_online=True)
                        if success:
                            self._log(f"  ✓ {msg}")
                        else:
                            self._log(f"  ⚠ {msg}")
                    api_prompt = BlenderAPIChecker.get_api_summary_for_prompt()
                    if api_prompt:
                        self._log("  📚 已加载 API 参考信息")
            except Exception as e:
                self._log(f"  ⚠ API 检测失败: {e}")

            # Phase 2: Plan — 先查 PlanCache，相似目标直接复用计划结构
            self._log("Phase 2/4 · Planning — 制定执行计划...", "planning")

            # 先查 PlanCache（磁盘）
            cached_plan = PlanCache.find(goal, self.model_id)
            if cached_plan and not _attached_images:
                # 命中计划缓存：复用步骤结构，跳过规划 LLM 调用
                sim_pct = int(cached_plan.get("_similarity", 0) * 100)
                self._log(f"  📦 计划缓存命中 (相似度 {sim_pct}%)，跳过规划 LLM")
                alternatives = [{
                    "name": "缓存方案",
                    "description": cached_plan.get("analysis", goal),
                    "steps": cached_plan["steps"],
                    "verification": cached_plan.get("verification", []),
                }]
                plan_data = cached_plan
            else:
                # 未命中：调用 LLM 规划
                examples = ExamplesLibrary.search_examples(goal, limit=2)
                examples_prompt = ""
                if examples:
                    self._log(f"  找到 {len(examples)} 个相关示例")
                    examples_prompt = ExamplesLibrary.format_examples_for_prompt(examples)


                mcp_desc = BlenderMCP.get_tools_prompt()
                sys_prompt = PLAN_SYSTEM_PROMPT.replace("{mcp_tools}", mcp_desc)

                # 注入项目偏好 + 版本信息（统一与 Agent 模式一致）
                project_section = ProjectContext.get_prompt_section()
                version_section = BlenderVersionInfo.get_prompt_section()
                if project_section or version_section:
                    sys_prompt = sys_prompt + version_section + project_section

                user_msg = f"目标: {goal}\n\n当前场景状态:\n{scene_ctx}{examples_prompt}{api_prompt}"

                ref_images = [img["base64"] for img in _attached_images if img.get("base64")]
                if ref_images:
                    self._log(f"  📎 附加 {len(ref_images)} 张参考图片")
                    user_msg += f"\n\n（用户附加了 {len(ref_images)} 张参考图片，请参考图片内容进行规划）"
                    reply = self._call_llm_with_images(sys_prompt, user_msg, ref_images)
                else:
                    reply = self._call_llm(sys_prompt, user_msg)
                plan_data = _extract_json(reply)

                # --- 兼容旧格式 + 解析 alternatives ---
                alternatives = []
                if plan_data and "alternatives" in plan_data and plan_data["alternatives"]:
                    alternatives = plan_data["alternatives"]
                elif plan_data and "steps" in plan_data:
                    alternatives = [{
                        "name": "默认方案",
                        "description": plan_data.get("analysis", goal),
                        "steps": plan_data["steps"],
                        "verification": plan_data.get("verification", []),
                    }]

                # 规划成功后保存到 PlanCache（只保存无参考图的纯文本规划）
                if alternatives and not ref_images:
                    chosen_for_cache = alternatives[0]
                    PlanCache.save(goal, self.model_id, {
                        "steps": chosen_for_cache["steps"],
                        "analysis": plan_data.get("analysis", goal) if plan_data else goal,
                        "verification": chosen_for_cache.get("verification", []),
                    })

            if not alternatives:
                self._log("  规划失败，使用单步回退方案")
                alternatives = [{
                    "name": "回退方案",
                    "description": goal,
                    "steps": [{"id": 1, "description": goal, "code_hint": goal}],
                    "verification": [],
                }]

            # --- 方案选择 ---
            selected_idx = 0
            if len(alternatives) > 1:
                # 多方案：展示给用户选择（Agent 和 Ask 模式都需要选）
                self._log(f"  生成了 {len(alternatives)} 个方案，等待选择...")
                for i, alt in enumerate(alternatives):
                    self._log(f"    方案{i+1}: {alt['name']} — {alt.get('description', '')[:40]} ({len(alt['steps'])}步)")
                selected_idx = self._request_plan_select_sync(alternatives)
                self._log(f"  ✓ 已选择: 方案{selected_idx + 1} — {alternatives[selected_idx]['name']}")
            elif len(alternatives) == 1:
                self._log(f"  方案: {alternatives[0].get('name', '默认')} ({len(alternatives[0]['steps'])}步)")

            if _agent_state["stop_requested"]:
                raise InterruptedError("用户停止")

            # 从选中的方案构建 plan
            chosen = alternatives[selected_idx]
            plan = {
                "analysis": plan_data.get("analysis", "") if plan_data else goal,
                "steps": chosen["steps"],
                "verification": chosen.get("verification", []),
            }

            self._update_plan(plan)
            self._log(f"  计划: {plan.get('analysis', '')}")
            for s in plan["steps"]:
                self._log(f"    步骤{s['id']}: {s['description']}")

            if _agent_state["stop_requested"]:
                raise InterruptedError("用户停止")

            # Phase 3: Execute
            self._log("Phase 3/4 · Execute — 逐步执行...", "executing")

            max_code_retries = 3      # 代码生成重试次数
            max_exec_retries = 2      # 执行失败后重试次数（带错误反馈）
            max_visual_retries = 2    # 视觉验证失败后重试次数
            pipeline_failed = False   # 关键步骤失败标记

            for step in plan["steps"]:
                if _agent_state["stop_requested"]:
                    raise InterruptedError("用户停止")
                if pipeline_failed:
                    self._log(f"  ⏭ 跳过步骤 {step['id']}: 前置步骤失败，无法继续")
                    continue

                sid = step["id"]
                self._log(f"  ▶ 执行步骤 {sid}: {step['description']}")

                step_success = False

                # === 外层: 整步重试循环（涵盖生成+执行+视觉验证） ===
                for step_attempt in range(max_exec_retries + 1):
                    if _agent_state["stop_requested"]:
                        raise InterruptedError("用户停止")

                    # --- 1) 代码生成（含格式重试） ---
                    code = ""
                    error_feedback = ""
                    for retry in range(max_code_retries):
                        if _agent_state["stop_requested"]:
                            raise InterruptedError("用户停止")

                        scene_ctx = BlenderRAG.get_scene_context_text()
                        history_text = self._build_history_text()

                        retry_hint = ""
                        if retry > 0:
                            retry_hint = f"\n\n⚠ 上一次生成的回复中未包含有效的 Python 代码块。请务必用 ```python``` 包裹代码。这是第 {retry + 1} 次尝试。"

                        user_msg = (
                            f"当前步骤: {step['description']}\n"
                            f"代码提示: {step.get('code_hint', '')}\n\n"
                            f"当前场景:\n{scene_ctx}"
                            f"{history_text}"
                            f"{retry_hint}"
                            f"{error_feedback}"
                        )

                        # 截取当前视口截图，让 LLM "看着写"代码
                        viewport_images = []
                        if self.enable_screenshot_verify:
                            vp_b64 = self._request_screenshot_sync()
                            if vp_b64:
                                viewport_images.append(vp_b64)
                                user_msg += "\n\n（附带当前视口截图，请参考实际场景状态生成代码）"

                        # 如果上一步有执行后截图，也带上
                        if self.conversation_history and self.conversation_history[-1].get("screenshot_b64"):
                            prev_screenshot = self.conversation_history[-1]["screenshot_b64"]
                            viewport_images.append(prev_screenshot)
                            user_msg += "\n（附带上一步执行后的截图）"

                        if viewport_images:
                            reply = self._call_llm_with_images(EXEC_SYSTEM_PROMPT, user_msg, viewport_images)
                        else:
                            reply = self._call_llm(EXEC_SYSTEM_PROMPT, user_msg)
                        code = _extract_python_code(reply)

                        if code.strip():
                            break
                        self._log(f"    ⚠ 步骤 {sid} 第 {retry + 1} 次未生成有效代码，重试...")

                    if not code.strip():
                        if step_attempt < max_exec_retries:
                            self._log(f"    ⚠ 步骤 {sid} 未生成有效代码，重新尝试整步 (第{step_attempt + 2}次)...")
                            error_feedback = (
                                f"\n\n⚠ 上一轮完全未能生成有效的 Python 代码块。"
                                f"请务必用 ```python``` 包裹代码，只输出可执行代码。这是第 {step_attempt + 2} 次尝试。"
                            )
                            continue  # 外层 step_attempt 重试
                        self._log(f"    ❌ 步骤 {sid} 经过多次尝试仍未生成有效代码，中止")
                        break  # 最终放弃

                    # --- 2) Ask 模式确认 ---
                    try:
                        is_ask_mode = bpy.context.window_manager.ai_agent.run_mode == "ask"
                    except Exception:
                        is_ask_mode = False

                    if is_ask_mode:
                        action = self._request_code_confirm_sync(code, sid, step['description'])
                        if action == "skip":
                            self._log(f"    ⏭ 用户跳过步骤 {sid}")
                            self.conversation_history.append({
                                "step_id": sid,
                                "description": step['description'],
                                "code": code,
                                "status": "Skipped",
                                "logs": [],
                                "attempt": step_attempt + 1,
                            })
                            break  # 跳出 step_attempt，标记未成功

                        # 用户确认后，代码已在 AI_OT_confirm_code 中执行
                        # 直接读取执行结果
                        exec_logs = _exec_result["logs"][:]
                        exec_status = _exec_result["status"]
                    else:
                        # --- 3) Agent 模式：直接执行代码 ---
                        exec_logs, exec_status = self._execute_code_sync(
                            code, sid, step['description']
                        )
                        # 代码执行后场景状态变化，使 SceneContextCache 失效
                        if exec_status == "Success":
                            SceneContextCache.invalidate()

                    self.conversation_history.append({
                        "step_id": sid,
                        "description": step['description'],
                        "code": code,
                        "status": exec_status,
                        "logs": exec_logs,
                        "attempt": step_attempt + 1,
                        "screenshot_b64": "",  # 执行后截图，下一步生成时使用
                    })

                    if exec_status == "Success" and self.enable_screenshot_verify:
                        # 执行成功后截图，存入历史供下一步参考
                        post_b64 = self._request_screenshot_sync()
                        if post_b64:
                            self.conversation_history[-1]["screenshot_b64"] = post_b64

                    if exec_status != "Success":
                        self._log(f"    ⚠ 步骤 {sid} 执行出错 (第{step_attempt + 1}次): {exec_status}")
                        if step_attempt < max_exec_retries:
                            error_feedback = (
                                f"\n\n⚠ 上一次执行失败，错误信息:\n{exec_logs}\n"
                                f"请分析错误原因并重新生成修正后的代码。这是第 {step_attempt + 2} 次尝试。"
                            )
                            self._log(f"    🔄 将带错误反馈重新生成代码...")
                            continue  # 重试整步
                        else:
                            self._log(f"    ✗ 步骤 {sid} 经过 {max_exec_retries + 1} 次尝试仍执行失败")
                            break

                    # --- 3) 截图验证（执行成功后） ---
                    if self.enable_screenshot_verify:
                        visual_ok = True
                        for v_retry in range(max_visual_retries + 1):
                            sv_result = self._screenshot_verify(step['description'], goal)
                            if sv_result.get("visual_pass", True) or sv_result.get("skipped"):
                                visual_ok = True
                                break

                            visual_ok = False
                            issues = sv_result.get("issues", [])
                            fix_suggestion = sv_result.get("fix_suggestion", "")
                            self.conversation_history[-1]["visual_issues"] = issues
                            self.conversation_history[-1]["fix_suggestion"] = fix_suggestion

                            if v_retry < max_visual_retries and fix_suggestion:
                                self._log(f"    📸 视觉验证未通过，尝试修正 (第{v_retry + 1}次)...")
                                # 用 fix_suggestion 作为反馈重新生成
                                error_feedback = (
                                    f"\n\n⚠ 代码执行成功但视觉验证未通过。\n"
                                    f"问题: {'; '.join(issues[:3])}\n"
                                    f"修正建议: {fix_suggestion}\n"
                                    f"请根据以上反馈重新生成修正后的完整代码。"
                                )
                                # 重新生成并执行修正代码
                                scene_ctx = BlenderRAG.get_scene_context_text()
                                history_text = self._build_history_text()
                                user_msg = (
                                    f"当前步骤: {step['description']}\n"
                                    f"代码提示: {step.get('code_hint', '')}\n\n"
                                    f"当前场景:\n{scene_ctx}"
                                    f"{history_text}"
                                    f"{error_feedback}"
                                )
                                reply = self._call_llm(EXEC_SYSTEM_PROMPT, user_msg)
                                fix_code = _extract_python_code(reply)
                                if fix_code.strip():
                                    fix_logs, fix_status = self._execute_code_sync(
                                        fix_code, f"{sid}_vfix{v_retry+1}", step['description']
                                    )
                                    self.conversation_history.append({
                                        "step_id": f"{sid}_vfix{v_retry+1}",
                                        "description": f"视觉修正: {step['description']}",
                                        "code": fix_code,
                                        "status": fix_status,
                                        "logs": fix_logs,
                                    })
                                    if fix_status != "Success":
                                        self._log(f"    ⚠ 视觉修正代码执行失败: {fix_status}")
                                        break
                                    # 继续循环，再次截图验证
                                else:
                                    self._log(f"    ⚠ 视觉修正未生成有效代码")
                                    break
                            else:
                                self._log(f"    📸 视觉验证未通过且无法自动修正")

                        if not visual_ok:
                            if step_attempt < max_exec_retries:
                                self._log(f"    🔄 视觉验证最终未通过，重试整步...")
                                error_feedback = (
                                    f"\n\n⚠ 上一次执行的代码视觉验证未通过。\n"
                                    f"问题: {'; '.join(issues[:3])}\n"
                                    f"请用完全不同的方式重新实现这一步。"
                                )
                                continue
                            else:
                                self._log(f"    ✗ 步骤 {sid} 视觉验证最终未通过")
                                break

                    # 走到这里说明执行成功且验证通过
                    step_success = True
                    break

                if not step_success:
                    self._log(f"    ❌ 步骤 {sid} 最终失败，中止后续步骤")
                    pipeline_failed = True

            if _agent_state["stop_requested"]:
                raise InterruptedError("用户停止")

            # Phase 4: Verify — 多方向截图验证 + 步骤完成性检查
            self._log("Phase 4/4 · Verify — 验证结果...", "verifying")

            if _agent_state["stop_requested"]:
                raise InterruptedError("用户停止")

            # 1) 结构化验证（快速检查）
            struct_pass = True
            expectations = plan.get("verification", [])
            if expectations:
                result = BlenderVerifier.verify_expectations(expectations)
                struct_pass = result["all_pass"]
                self._log(f"  结构化验证: {'通过' if struct_pass else '未通过'}")
                for r in result["results"]:
                    icon = "✓" if r["pass"] else "✗"
                    self._log(f"    {icon} {r['check']}")

            # 2) 多方向截图验证（视觉确认）
            visual_pass = True
            visual_issues_all = []
            if self.enable_screenshot_verify:
                self._log("  📸 多方向截图验证...")

                # 定义多个视角进行截图验证
                view_angles = [
                    ("当前视角", None),  # 聚焦后的当前视角
                    ("正面视角", (1.5708, 0, 0)),       # 正面 (X=90°)
                    ("顶部视角", (0, 0, 0)),             # 顶视 (全0=俯视)
                    ("侧面视角", (1.5708, 0, -1.5708)),  # 侧面 (Z=-90°)
                ]

                for view_name, rotation in view_angles:
                    if _agent_state["stop_requested"]:
                        raise InterruptedError("用户停止")

                    # 切换视角（如果指定了旋转角度）+ 重新聚焦
                    if rotation is not None:
                        view_code = (
                            f"import bpy, mathutils\n"
                            f"for area in bpy.context.screen.areas:\n"
                            f"    if area.type == 'VIEW_3D':\n"
                            f"        rv3d = area.spaces[0].region_3d\n"
                            f"        rv3d.view_rotation = mathutils.Euler({rotation}).to_quaternion()\n"
                            f"        rv3d.view_perspective = 'PERSP'\n"
                            f"        with bpy.context.temp_override(area=area, region=area.regions[-1]):\n"
                            f"            bpy.ops.view3d.view_selected()\n"
                            f"        break\n"
                        )
                        self._execute_code_sync(view_code, f"view_{view_name}", f"切换到{view_name}")
                        import time
                        time.sleep(0.3)  # 等待视口刷新

                    sv_result = self._screenshot_verify(
                        f"[{view_name}] 整体验证 — {goal}", goal
                    )

                    if sv_result.get("skipped"):
                        continue

                    if sv_result.get("visual_pass", True):
                        self._log(f"    ✓ {view_name}: 通过")
                    else:
                        visual_pass = False
                        issues = sv_result.get("issues", [])
                        visual_issues_all.extend(issues)
                        self._log(f"    ✗ {view_name}: 未通过")
                        for issue in issues[:2]:
                            self._log(f"      ⚠ {issue[:60]}")

                if visual_pass:
                    self._log("  📸 多方向视觉验证全部通过")
                else:
                    self._log(f"  📸 视觉验证存在问题 ({len(visual_issues_all)} 项)")

            # 3) LLM 轻量验证 — 仅检查步骤是否都执行了
            self._log("  🔍 检查步骤完成性...")
            steps_executed = []
            steps_missed = []
            for step in plan["steps"]:
                sid = step["id"]
                executed = any(
                    h["step_id"] == sid and h["status"] == "Success"
                    for h in self.conversation_history
                )
                if executed:
                    steps_executed.append(sid)
                else:
                    steps_missed.append(sid)

            all_steps_done = len(steps_missed) == 0
            self._log(f"  步骤完成: {len(steps_executed)}/{len(plan['steps'])}")
            if steps_missed:
                self._log(f"  未完成步骤: {steps_missed}")

            # 4) 综合判定
            overall_pass = struct_pass and all_steps_done
            # 视觉问题作为警告，不阻断结果
            if not visual_pass:
                self._log("  ⚠ 视觉验证有问题，请人工检查截图中标注的问题")

            self._log("=" * 40)
            if overall_pass:
                self._log("✅ 目标达成！", "done")
                self.result_queue.put({"success": True, "plan": plan})
            else:
                self._log("⚠ 目标未完全达成，请检查结果", "done")
                self.result_queue.put({"success": False, "plan": plan})

        except InterruptedError as e:
            self._log(f"⏹ 已停止: {e}", "stopped")
            self.result_queue.put({"success": False, "stopped": True})
        except Exception as e:
            self._log(f"❌ Agent 异常: {e}", "error")
            self.result_queue.put({"success": False, "error": str(e)})


# ------------------------------------------------------------
#  Timer 回调 - 处理队列消息，刷新 UI
# ------------------------------------------------------------


def _timer_callback():
    global _agent_state

    # 处理日志队列
    while not _log_queue.empty():
        try:
            item = _log_queue.get_nowait()
            if item["type"] == "log":
                _agent_state["logs"].append(item["msg"])
                _agent_state["phase"] = item["phase"]
                print(f"[Agent] {item['msg']}")
            elif item["type"] == "plan":
                _agent_state["plan"] = item["plan"]
            elif item["type"] == "exec_code":
                # Agent 模式：在主线程执行代码
                code = item["code"]
                step_desc = item.get("description", f"步骤 {item['step_id']}")
                logs, status = MinimalCodeExecutor.execute(code)
                for log_msg in logs:
                    _agent_state["logs"].append(log_msg)
                if status == "Success":
                    _agent_state["logs"].append(f"    ✓ 步骤 {item['step_id']} 完成")
                    if OperationRecorder.is_recording():
                        OperationRecorder.add_operation("auto", code, step_desc)
                else:
                    _agent_state["logs"].append(f"    ✗ 步骤 {item['step_id']} 失败: {status}")
                # 将执行结果写入共享变量，并通知后台线程
                _exec_result["logs"] = logs
                _exec_result["status"] = status
                _exec_done_event.set()
            elif item["type"] == "code_confirm":
                # Ask 模式（新机制）：存储待确认代码，后台线程通过 _code_confirm_event 等待
                _agent_state["pending_code"] = item["code"]
                _agent_state["pending_step"] = {
                    "step_id": item["step_id"],
                    "description": item.get("description", f"步骤 {item['step_id']}"),
                }
                _agent_state["logs"].append(f"⏸ 等待确认: {item.get('description', '')[:40]}")
            elif item["type"] == "plan_select":
                # 多方案选择：存储待选方案，后台线程通过 _plan_select_event 等待
                _agent_state["pending_alternatives"] = item["alternatives"]
                _agent_state["logs"].append("📋 请选择执行方案...")
            elif item["type"] == "screenshot":
                # 在主线程中截取视口截图
                try:
                    image_b64 = _capture_viewport_screenshot()
                    _screenshot_result["image_base64"] = image_b64
                    _screenshot_result["error"] = "" if image_b64 else "截图为空"
                except Exception as e:
                    _screenshot_result["image_base64"] = ""
                    _screenshot_result["error"] = str(e)
                _screenshot_done_event.set()
        except queue.Empty:
            break

    # 处理结果队列
    while not _result_queue.empty():
        try:
            result = _result_queue.get_nowait()
            _agent_state["success"] = result.get("success", False)
            _agent_state["running"] = False
            if result.get("stopped"):
                _agent_state["phase"] = "stopped"
            # 运行结束，保存会话
            _sync_state_to_session()
            SessionManager.save_current()
        except queue.Empty:
            break

    # 强制刷新所有区域
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()

    # 如果还在运行，继续 timer
    if _agent_state["running"]:
        return 0.1  # 100ms 后再次调用
    return None  # 停止 timer


# ------------------------------------------------------------
#  Blender PropertyGroup
# ------------------------------------------------------------

# ------------------------------------------------------------
#  API 提供商配置
# ------------------------------------------------------------

API_PROVIDERS = {
    "deepseek": {
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "endpoint": "/v1/chat/completions",
        "default_model": "deepseek-chat",
        "models": ["deepseek-chat", "deepseek-coder", "deepseek-reasoner"],
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com",
        "endpoint": "/v1/chat/completions",
        "default_model": "gpt-4o",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo", "o1", "o1-mini", "o1-pro", "o3-mini"],
    },
    "claude": {
        "name": "Claude (Anthropic)",
        "base_url": "https://api.anthropic.com",
        "endpoint": "/v1/messages",
        "default_model": "claude-sonnet-4-20250514",
        "models": ["claude-sonnet-4-20250514", "claude-opus-4-20250514", "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"],
        "use_anthropic_format": True,
    },
    "gemini": {
        "name": "Gemini (Google)",
        "base_url": "https://generativelanguage.googleapis.com",
        "endpoint": "/v1beta/openai/chat/completions",  # OpenAI 兼容端点
        "default_model": "gemini-2.0-flash",
        "models": ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-pro", "gemini-1.5-flash"],
    },
    "custom": {
        "name": "自定义 API",
        "base_url": "",
        "endpoint": "/v1/chat/completions",
        "default_model": "",
        "models": [],
    },
}

# 已知 API 端点映射（用于智能补全）
KNOWN_API_ENDPOINTS = {
    "api.openai.com": "/v1/chat/completions",
    "api.deepseek.com": "/v1/chat/completions",
    "api.anthropic.com": "/v1/messages",
    "generativelanguage.googleapis.com": "/v1beta/openai/chat/completions",
    "api.moonshot.cn": "/v1/chat/completions",
    "api.minimax.chat": "/v1/text/chatcompletion_v2",
    "api.siliconflow.cn": "/v1/chat/completions",
    "api.together.xyz": "/v1/chat/completions",
    "api.groq.com": "/openai/v1/chat/completions",
    "api.mistral.ai": "/v1/chat/completions",
    "api.cohere.ai": "/v1/chat",
    "api.duojie.games": "/v1/chat/completions",  # OpenAI 兼容格式
    "dashscope.aliyuncs.com": "/compatible-mode/v1/chat/completions",
}


def _get_smart_endpoint(base_url: str) -> str:
    """根据 base_url 智能推断 API 端点"""
    if not base_url:
        return "/v1/chat/completions"

    base_url = base_url.rstrip("/")

    # 如果已经包含完整路径，直接返回空（使用原URL）
    if any(ep in base_url for ep in ["/chat/completions", "/messages", "/responses", "/chatcompletion"]):
        return ""

    # 从已知映射中查找
    for domain, endpoint in KNOWN_API_ENDPOINTS.items():
        if domain in base_url:
            return endpoint

    # 默认使用 OpenAI 兼容格式
    return "/v1/chat/completions"


def _build_api_url(provider: str, base_url: str) -> str:
    """构建完整的 API URL"""
    if provider != "custom":
        # 使用预设提供商配置
        config = API_PROVIDERS.get(provider, {})
        return config.get("base_url", "") + config.get("endpoint", "/v1/chat/completions")

    # 自定义 API：智能补全
    if not base_url:
        return ""

    base_url = base_url.rstrip("/")

    # 如果已经是完整 URL，直接返回
    if any(ep in base_url for ep in ["/chat/completions", "/messages", "/responses", "/chatcompletion"]):
        return base_url

    # 智能补全端点
    endpoint = _get_smart_endpoint(base_url)
    if endpoint:
        # 处理 /v1 结尾的情况
        if base_url.endswith("/v1") and endpoint.startswith("/v1"):
            endpoint = endpoint[3:]  # 去掉 /v1 前缀
        return base_url + endpoint

    return base_url


def _on_provider_update(self, context):
    """当提供商改变时，更新默认模型"""
    provider = self.api_provider
    if provider != "custom":
        config = API_PROVIDERS.get(provider, {})
        if config.get("default_model") and not self.model_id:
            self.model_id = config["default_model"]
    # 保存设置到文件
    _save_user_settings()


def _get_provider_items(self, context):
    """动态生成提供商列表"""
    items = [
        ("deepseek", "DeepSeek", "DeepSeek 官方 API"),
        ("openai", "OpenAI", "OpenAI 官方 API (GPT-4o, o1 等)"),
        ("claude", "Claude", "Anthropic Claude API"),
        ("gemini", "Gemini", "Google Gemini API"),
        ("custom", "自定义", "自定义 API 端点（兼容 OpenAI 格式）"),
    ]
    return items


# ------------------------------------------------------------
#  用户设置持久化 - JSON 文件存储
# ------------------------------------------------------------

_settings_loading = False  # 防止加载时触发保存


def _get_settings_path() -> str:
    """获取用户设置文件路径（保存到插件根目录）"""
    addon_dir = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(addon_dir, "setting.json")


def _load_user_settings() -> dict:
    """从 JSON 文件加载用户设置"""
    try:
        settings_path = _get_settings_path()
        print(f"[Settings] 加载路径: {settings_path}")
        if os.path.exists(settings_path):
            with open(settings_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                print(f"[Settings] 加载成功!")
                return data
        else:
            print(f"[Settings] 文件不存在")
    except Exception as e:
        print(f"[Settings] 加载失败: {e}")
    return {}


def _save_user_settings():
    """保存用户设置到 JSON 文件"""
    global _settings_loading
    if _settings_loading:
        return

    try:
        prefs = bpy.context.window_manager.ai_agent
        settings = {
            "api_provider": prefs.api_provider,
            "api_base_url": prefs.api_base_url,
            "api_key": prefs.api_key,
            "model_id": prefs.model_id,
            "max_tokens": prefs.max_tokens,
            "enable_local_cache": prefs.enable_local_cache,
            "enable_screenshot_verify": prefs.enable_screenshot_verify,
            "enable_api_check": prefs.enable_api_check,
        }
        settings_path = _get_settings_path()
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
        print(f"[Settings] 已保存到: {settings_path}")
    except Exception as e:
        print(f"[Settings] 保存失败: {e}")
        import traceback
        traceback.print_exc()


def _apply_user_settings():
    """将 JSON 文件中的设置应用到当前属性"""
    global _settings_loading
    settings = _load_user_settings()
    if not settings:
        return

    _settings_loading = True
    try:
        prefs = bpy.context.window_manager.ai_agent

        # api_provider 需要特殊处理
        if "api_provider" in settings:
            provider = settings["api_provider"]
            # 验证是否是有效的提供商
            valid_providers = ["deepseek", "openai", "claude", "gemini", "custom"]
            if provider in valid_providers:
                prefs.api_provider = provider
                print(f"[Settings] 设置提供商: {provider}")

        if "api_base_url" in settings:
            prefs.api_base_url = settings["api_base_url"]
        if "api_key" in settings:
            prefs.api_key = settings["api_key"]
        if "model_id" in settings:
            prefs.model_id = settings["model_id"]
        if "max_tokens" in settings:
            prefs.max_tokens = settings["max_tokens"]
        if "enable_local_cache" in settings:
            prefs.enable_local_cache = settings["enable_local_cache"]
        if "enable_screenshot_verify" in settings:
            prefs.enable_screenshot_verify = settings["enable_screenshot_verify"]
        if "enable_api_check" in settings:
            prefs.enable_api_check = settings["enable_api_check"]
        print("[Settings] 已应用用户设置")
    except Exception as e:
        print(f"[Settings] 应用失败: {e}")
    finally:
        _settings_loading = False


def _on_setting_update(self, context):
    """设置更新时自动保存"""
    _save_user_settings()


# ------------------------------------------------------------
#  Addon Preferences - 显示设置界面
# ------------------------------------------------------------

def _get_addon_name():
    """获取插件名称（兼容不同安装方式）"""
    return __name__.split(".")[0] if "." in __name__ else __name__


class AIAgentPreferences(bpy.types.AddonPreferences):
    """插件偏好设置 - 显示设置界面"""
    bl_idname = _get_addon_name()

    def draw(self, context):
        layout = self.layout
        prefs = context.window_manager.ai_agent

        layout.label(text="API 设置 (自动保存到本地 JSON)", icon="CHECKMARK")

        col = layout.column(align=True)
        col.prop(prefs, "api_provider", text="提供商")

        if prefs.api_provider == "custom":
            col.prop(prefs, "api_base_url", text="API 地址")
            full_url = _build_api_url("custom", prefs.api_base_url.strip())
            if full_url and prefs.api_base_url.strip():
                col.label(text=f"→ {full_url}", icon="URL")

        col.prop(prefs, "api_key")

        provider = prefs.api_provider
        if provider != "custom" and provider in API_PROVIDERS:
            config = API_PROVIDERS[provider]
            models = config.get("models", [])
            if models:
                col.label(text=f"推荐: {', '.join(models[:3])}", icon="INFO")

        col.prop(prefs, "model_id")
        col.prop(prefs, "max_tokens", slider=True)

        layout.separator()
        col = layout.column(align=True)
        col.prop(prefs, "enable_local_cache", text="启用本地缓存", icon="FUND")
        col.prop(prefs, "enable_screenshot_verify", text="截图验证", icon="IMAGE_DATA")
        col.prop(prefs, "enable_api_check", text="模型联网检测API", icon="URL")

        layout.separator()
        layout.operator("ai_agent.save_settings", text="手动保存设置", icon="FILE_TICK")


class AI_OT_save_settings(bpy.types.Operator):
    """手动保存设置"""
    bl_idname = "ai_agent.save_settings"
    bl_label = "保存设置"
    bl_description = "手动保存当前设置到本地文件"

    def execute(self, context):
        _save_user_settings()
        self.report({"INFO"}, "设置已保存")
        return {"FINISHED"}


def get_api_settings():
    """获取 API 设置"""
    return bpy.context.window_manager.ai_agent


class AIAgentSettings(bpy.types.PropertyGroup):
    api_provider: EnumProperty(
        name="API 提供商",
        description="选择 API 提供商",
        items=_get_provider_items,
        default=0,
        update=_on_provider_update,
    )
    api_base_url: StringProperty(
        name="API Base URL",
        description="自定义 API 地址（仅自定义模式需要填写）",
        default="",
        update=_on_setting_update,
    )
    api_key: StringProperty(
        name="API Key",
        subtype="PASSWORD",
        default="",
        update=_on_setting_update,
    )
    model_id: StringProperty(
        name="Model ID",
        default="",
        update=_on_setting_update,
    )
    goal: StringProperty(
        name="Goal",
        description="你想让 AI 在 Blender 中完成什么？",
        default="在原点添加一个球，命名为 Ball，半径 1.2",
    )
    max_tokens: IntProperty(
        name="Max Tokens",
        description="LLM 单次回复最大 token 数",
        default=16384, min=1024, max=65536,
        step=1024,
        update=_on_setting_update,
    )
    run_mode: EnumProperty(
        name="运行模式",
        description="选择 Agent 的运行模式",
        items=[
            ("agent", "Agent", "LLM 自主调用工具，真正的 Tool-Use 闭环（推荐）"),
            ("plan",  "Plan",  "规划模式：先生成执行计划，再逐步自动执行"),
            ("ask",   "Ask",   "确认模式：每步执行前询问用户确认"),
        ],
        default="agent",
    )
    show_config: BoolProperty(
        name="Show Config",
        default=False,
    )
    show_stats: BoolProperty(
        name="Show Stats",
        default=False,
    )
    show_examples: BoolProperty(
        name="Show Examples",
        default=False,
    )
    enable_local_cache: BoolProperty(
        name="本地缓存",
        description="启用后，相同目标的执行计划和相同请求的 LLM 响应将被磁盘缓存，重启 Blender 后仍有效",
        default=True,
        update=_on_setting_update,
    )
    max_keyframes: IntProperty(
        name="最大关键帧数",
        description="保存示例时每条曲线最多保存的关键帧数量",
        default=100,
        min=1,
        max=9999,
    )
    max_materials_per_mesh: IntProperty(
        name="每物体最大材质数",
        description="保存示例时每个物体最多保存的材质数量",
        default=10,
        min=1,
        max=999,
    )
    max_nodes_per_material: IntProperty(
        name="每材质最大节点数",
        description="保存示例时每个材质最多保存的节点数量",
        default=100,
        min=1,
        max=9999,
    )
    enable_screenshot_verify: BoolProperty(
        name="截图验证",
        description="每步执行后截取视口截图，发送给 LLM 进行视觉验证",
        default=True,
        update=_on_setting_update,
    )
    enable_api_check: BoolProperty(
        name="模型联网检测API",
        description="启用后，Agent 会联网获取 Blender API 文档，检测 API 兼容性并提供给模型参考",
        default=False,
        update=_on_setting_update,
    )


# ------------------------------------------------------------
#  Operator – 运行 Agent (异步)
# ------------------------------------------------------------

class AI_OT_agent_run(bpy.types.Operator):
    bl_idname = "ai_agent.run"
    bl_label = "Run Agent"
    bl_description = "启动 AI Agent (异步执行，实时显示)"
    bl_options = {"REGISTER"}

    def execute(self, context):
        global _agent_state, _log_queue, _result_queue

        if _agent_state["running"]:
            self.report({"WARNING"}, "Agent 正在运行中...")
            return {"CANCELLED"}

        settings = context.window_manager.ai_agent
        # 从 Preferences 读取 API 设置（持久化）
        prefs = get_api_settings()

        provider = prefs.api_provider
        api_key = prefs.api_key.strip()
        model_id = prefs.model_id.strip()
        goal = settings.goal.strip()

        # 根据提供商获取 base_url
        if provider == "custom":
            base_url = prefs.api_base_url.strip()
            if not base_url:
                self.report({"ERROR"}, "自定义模式需要填写 API Base URL")
                return {"CANCELLED"}
        else:
            # 预设提供商：从配置中获取 base_url
            base_url = API_PROVIDERS.get(provider, {}).get("base_url", "")

        if not api_key or not model_id:
            self.report({"ERROR"}, "请先配置 API Key 和 Model ID")
            return {"CANCELLED"}
        if not goal:
            self.report({"ERROR"}, "请输入目标")
            return {"CANCELLED"}

        # 保留历史日志，添加分隔线
        if _agent_state["logs"]:
            _agent_state["logs"].append("")
            _agent_state["logs"].append("─" * 30)
            _agent_state["logs"].append("")

        _agent_state["phase"] = "starting"
        _agent_state["plan"] = None
        _agent_state["success"] = None
        _agent_state["running"] = True
        _agent_state["stop_requested"] = False

        # 添加用户输入到日志
        _agent_state["logs"].append(f"👤 {goal}")
        if _attached_images:
            _agent_state["logs"].append(f"📎 附加 {len(_attached_images)} 张参考图片")

        # 保存目标到当前会话
        session = _get_current_session()
        session.goal = goal

        # 清空队列
        while not _log_queue.empty():
            _log_queue.get_nowait()
        while not _result_queue.empty():
            _result_queue.get_nowait()


        run_mode = settings.run_mode

        if run_mode == "agent":
            # ── Agent 模式（LLM 自主工具调用）──
            _agent_state["logs"].append("🤖 [Agent 模式] LLM 自主工具调用")

            # 构建稳定上下文注入（类似 Claude Code 的 getUserContext/getSystemContext）
            project_ctx = ProjectContext.get_prompt_section()
            if project_ctx:
                _agent_state["logs"].append("  📋 已加载项目偏好文件")

            version_info = BlenderVersionInfo.get_prompt_section()

            # 按目标匹配相关示例（轻量 few-shot，只提步骤描述不含完整代码）
            examples_ctx = ""
            try:
                rel_examples = ExamplesLibrary.search_examples(goal, limit=2)
                if rel_examples:
                    examples_ctx = _format_examples_lightweight(rel_examples)
                    _agent_state["logs"].append(f"  📚 参考 {len(rel_examples)} 个相关示例")
            except Exception:
                pass

            def stop_check():
                return _agent_state["stop_requested"]

            engine = AgentLoopEngine(
                base_url=base_url,
                api_key=api_key,
                model_id=model_id,
                provider=provider,
                log_queue=_log_queue,
                exec_done_event=_exec_done_event,
                exec_result_dict=_exec_result,
                screenshot_done_event=_screenshot_done_event,
                screenshot_result_dict=_screenshot_result,
                result_queue=_result_queue,
                stop_flag_ref=stop_check,
                max_tokens=prefs.max_tokens,
                timeout=120,
                project_context=project_ctx,
                version_info=version_info,
                examples_context=examples_ctx,
            )
            thread = threading.Thread(
                target=engine.run,
                args=(goal,),
                daemon=True
            )
        else:
            # ── Plan / Ask 模式（经典规划执行）──
            agent = AsyncAgentCore(base_url, api_key, model_id, _log_queue, _result_queue,
                                   max_tokens=prefs.max_tokens,
                                   enable_screenshot_verify=prefs.enable_screenshot_verify,
                                   provider=provider)
            thread = threading.Thread(
                target=agent.run,
                args=(goal,),
                daemon=True
            )

        thread.start()

        # 启动 Timer 刷新 UI
        bpy.app.timers.register(_timer_callback, first_interval=0.1)

        mode_label = {"agent": "Agent", "plan": "Plan", "ask": "Ask"}.get(run_mode, run_mode)
        self.report({"INFO"}, f"Agent 已启动 ({mode_label} 模式)...")
        return {"FINISHED"}


# ------------------------------------------------------------
#  Operator – 停止 Agent
# ------------------------------------------------------------

class AI_OT_agent_stop(bpy.types.Operator):
    bl_idname = "ai_agent.stop"
    bl_label = "Stop"
    bl_description = "停止正在运行的 Agent"

    def execute(self, context):
        global _agent_state
        if _agent_state["running"]:
            _agent_state["stop_requested"] = True
            self.report({"INFO"}, "正在停止...")
        return {"FINISHED"}


# ------------------------------------------------------------
#  Operator – 清除日志
# ------------------------------------------------------------

class AI_OT_agent_clear(bpy.types.Operator):
    bl_idname = "ai_agent.clear"
    bl_label = "Clear"
    bl_description = "清除 Agent 日志和状态"

    def execute(self, context):
        global _agent_state
        if _agent_state["running"]:
            self.report({"WARNING"}, "Agent 正在运行，请先停止")
            return {"CANCELLED"}
        _agent_state = {
            "logs": [], "phase": "idle", "plan": None,
            "success": None, "running": False, "stop_requested": False,
            "pending_code": None, "pending_step": None, "pending_alternatives": None,
        }
        self.report({"INFO"}, "已清除")
        return {"FINISHED"}


# ------------------------------------------------------------
#  Operator – 编辑项目偏好文件（类似 CLAUDE.md）
# ------------------------------------------------------------

class AI_OT_edit_project_context(bpy.types.Operator):
    """在弹出对话框中编辑项目偏好文件"""
    bl_idname = "ai_agent.edit_project_context"
    bl_label = "编辑项目偏好"
    bl_description = "编辑 project_context.md，写入项目惯例、命名规范等，Agent 会自动读取注入"

    content: bpy.props.StringProperty(
        name="内容",
        description="project_context.md 的内容",
        default="",
    )

    def invoke(self, context, event):
        ProjectContext.ensure_default()
        self.content = ProjectContext.read_raw()
        return context.window_manager.invoke_props_dialog(self, width=500)

    def draw(self, context):
        layout = self.layout
        layout.label(text="项目偏好文件 (project_context.md)", icon="TEXT")
        layout.label(text="写入命名规范、材质风格、项目惯例等，Agent 启动时自动注入", icon="INFO")
        layout.separator()
        layout.prop(self, "content", text="")
        layout.separator()
        if ProjectContext.has_content():
            layout.label(text="✓ 当前已有有效内容，将注入 Agent system prompt", icon="CHECKMARK")
        else:
            layout.label(text="提示：填写实际内容后才会注入（注释不计入）", icon="INFO")

    def execute(self, context):
        ProjectContext.write(self.content)
        SystemPromptCache.invalidate_all()  # 内容变了，清除 prompt 缓存
        self.report({"INFO"}, "项目偏好已保存，下次 Agent 启动时生效")
        return {"FINISHED"}


class AI_OT_open_project_context(bpy.types.Operator):
    """在文件管理器中打开项目偏好文件"""
    bl_idname = "ai_agent.open_project_context"
    bl_label = "打开文件位置"
    bl_description = "在文件管理器中打开 project_context.md 所在目录"

    def execute(self, context):
        import subprocess
        ProjectContext.ensure_default()
        path = ProjectContext.get_path()
        folder = os.path.dirname(path)
        try:
            if os.name == 'nt':
                subprocess.Popen(f'explorer /select,"{path}"')
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', folder])
            else:
                subprocess.Popen(['xdg-open', folder])
            self.report({"INFO"}, f"已打开: {folder}")
        except Exception as e:
            self.report({"WARNING"}, f"无法打开文件夹: {e}")
        return {"FINISHED"}


# ------------------------------------------------------------
#  Operator – 更新 Blender API 缓存
# ------------------------------------------------------------

class AI_OT_update_api_cache(bpy.types.Operator):
    """联网更新 Blender API 缓存"""
    bl_idname = "ai_agent.update_api_cache"
    bl_label = "更新 API 缓存"
    bl_description = "联网获取 Blender Python API 文档，生成本地缓存供 Agent 参考"

    use_online: BoolProperty(
        name="联网获取",
        description="是否尝试从官方文档联网获取（否则仅使用本地信息）",
        default=True,
    )

    def execute(self, context):
        from .examples_manager import BlenderAPIChecker

        self.report({"INFO"}, "正在更新 API 缓存...")

        success, message = BlenderAPIChecker.update_api_cache(use_online=self.use_online)

        if success:
            self.report({"INFO"}, message)
        else:
            self.report({"ERROR"}, message)

        return {"FINISHED"}


class AI_OT_view_api_cache(bpy.types.Operator):
    """查看 API 缓存状态"""
    bl_idname = "ai_agent.view_api_cache"
    bl_label = "查看 API 缓存"
    bl_description = "查看当前 Blender API 缓存的状态和内容"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=400)

    def draw(self, context):
        from .examples_manager import BlenderAPIChecker

        layout = self.layout
        api_info = BlenderAPIChecker.load_api_cache()

        if not api_info:
            layout.label(text="API 缓存不存在", icon="ERROR")
            layout.operator(AI_OT_update_api_cache.bl_idname, text="立即生成", icon="FILE_REFRESH")
            return

        # 基本信息
        box = layout.box()
        box.label(text="API 缓存信息", icon="INFO")
        col = box.column(align=True)
        col.label(text=f"Blender 版本: {api_info.get('version', '?')}")
        col.label(text=f"生成时间: {api_info.get('generated', '?')[:19]}")
        col.label(text=f"数据来源: {api_info.get('source', '?')}")

        # 模块统计
        modules = api_info.get("modules", {})
        op_count = sum(m.get("count", 0) for m in modules.values())
        col.label(text=f"模块数: {len(modules)}, 操作符数: {op_count}")

        # 兼容性问题
        compat = api_info.get("mcp_compatibility", {})
        issues = compat.get("issues", [])
        if issues:
            box = layout.box()
            box.label(text=f"⚠ 兼容性问题 ({len(issues)})", icon="ERROR")
            for issue in issues[:5]:
                box.label(text=f"  {issue.get('description', '')}: {issue.get('status', '')}")

        # 版本建议
        recs = compat.get("recommendations", [])
        if recs:
            box = layout.box()
            box.label(text=f"💡 版本建议 ({len(recs)})", icon="LIGHT")
            for rec in recs[:3]:
                box.label(text=f"  {rec.get('note', '')[:50]}")

        # 操作按钮
        row = layout.row()
        row.operator(AI_OT_update_api_cache.bl_idname, text="重新生成", icon="FILE_REFRESH")


# ------------------------------------------------------------
#  Ask 模式确认 Operators
# ------------------------------------------------------------

class AI_OT_confirm_code(bpy.types.Operator):
    """确认执行代码"""
    bl_idname = "ai_agent.confirm_code"
    bl_label = "确认执行"
    bl_description = "确认并执行这段代码"

    def execute(self, context):
        global _agent_state
        if _agent_state["pending_code"]:
            code = _agent_state["pending_code"]
            step = _agent_state["pending_step"]
            _agent_state["pending_code"] = None
            _agent_state["pending_step"] = None

            # 在主线程执行代码
            logs, status = MinimalCodeExecutor.execute(code)
            for log_msg in logs:
                _agent_state["logs"].append(log_msg)
            if status == "Success":
                _agent_state["logs"].append(f"    ✓ 步骤 {step['step_id']} 完成")
                if OperationRecorder.is_recording():
                    OperationRecorder.add_operation("auto", code, step["description"])
            else:
                _agent_state["logs"].append(f"    ✗ 步骤 {step['step_id']} 失败: {status}")

            # 通知后台线程：执行结果
            _exec_result["logs"] = logs
            _exec_result["status"] = status
            _exec_done_event.set()

            # 通知 Ask 模式确认事件
            _code_confirm_result["action"] = "confirm"
            _code_confirm_event.set()

            self.report({"INFO"}, "已执行")
        return {"FINISHED"}


class AI_OT_reject_code(bpy.types.Operator):
    """拒绝执行代码"""
    bl_idname = "ai_agent.reject_code"
    bl_label = "跳过"
    bl_description = "跳过这段代码，继续下一步"

    def execute(self, context):
        global _agent_state
        if _agent_state["pending_code"]:
            step = _agent_state["pending_step"]
            _agent_state["logs"].append(f"    ⏭ 跳过步骤 {step['step_id']}")
            _agent_state["pending_code"] = None
            _agent_state["pending_step"] = None

            # 通知后台线程：用户跳过
            _code_confirm_result["action"] = "skip"
            _code_confirm_event.set()

            self.report({"INFO"}, "已跳过")
        return {"FINISHED"}


class AI_OT_select_plan(bpy.types.Operator):
    """选择执行方案"""
    bl_idname = "ai_agent.select_plan"
    bl_label = "选择方案"
    bl_description = "选择此方案执行"

    plan_index: IntProperty(default=0)

    def execute(self, context):
        global _agent_state
        _agent_state["pending_alternatives"] = None

        # 通知后台线程：用户选择了方案
        _plan_select_result["index"] = self.plan_index
        _plan_select_event.set()

        self.report({"INFO"}, f"已选择方案 {self.plan_index + 1}")
        return {"FINISHED"}


# ------------------------------------------------------------
#  图片附件 Operators
# ------------------------------------------------------------

class AI_OT_attach_image(bpy.types.Operator):
    """通过文件选择器添加参考图片"""
    bl_idname = "ai_agent.attach_image"
    bl_label = "添加图片"
    bl_description = "选择图片文件作为参考发送给 AI"

    filepath: StringProperty(subtype='FILE_PATH')
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)
    directory: StringProperty(subtype='DIR_PATH')

    filter_glob: StringProperty(
        default="*.png;*.jpg;*.jpeg;*.bmp;*.webp",
        options={'HIDDEN'},
    )

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        global _attached_images
        added = 0
        for f in self.files:
            fpath = os.path.join(self.directory, f.name)
            if not os.path.isfile(fpath):
                continue
            b64 = _image_file_to_base64(fpath)
            if b64:
                _attached_images.append({
                    "path": fpath,
                    "base64": b64,
                    "name": f.name,
                })
                added += 1
        if added:
            self.report({"INFO"}, f"已添加 {added} 张图片")
        else:
            self.report({"WARNING"}, "未能添加图片")
        return {"FINISHED"}


class AI_OT_paste_image(bpy.types.Operator):
    """从剪贴板粘贴图片"""
    bl_idname = "ai_agent.paste_image"
    bl_label = "粘贴图片"
    bl_description = "从剪贴板粘贴图片作为参考"

    def execute(self, context):
        global _attached_images
        try:
            from PIL import ImageGrab
            img = ImageGrab.grabclipboard()
            if img is None:
                self.report({"WARNING"}, "剪贴板中没有图片")
                return {"CANCELLED"}

            # 保存到临时文件
            temp_dir = tempfile.gettempdir()
            idx = len(_attached_images) + 1
            temp_path = os.path.join(temp_dir, f"ai_agent_paste_{idx}.png")
            img.save(temp_path, "PNG")

            b64 = _image_file_to_base64(temp_path)
            if b64:
                _attached_images.append({
                    "path": temp_path,
                    "base64": b64,
                    "name": f"粘贴图片_{idx}.png",
                })
                self.report({"INFO"}, "已粘贴图片")
            else:
                self.report({"WARNING"}, "图片读取失败")
                return {"CANCELLED"}
        except ImportError:
            # 自动安装 Pillow
            self.report({"INFO"}, "正在安装 Pillow...")
            try:
                import subprocess
                import sys
                subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
                self.report({"INFO"}, "Pillow 安装成功，请再次点击粘贴")
            except Exception as install_err:
                self.report({"ERROR"}, f"Pillow 安装失败: {str(install_err)[:50]}")
            return {"CANCELLED"}
        except Exception as e:
            self.report({"ERROR"}, f"粘贴失败: {str(e)[:50]}")
            return {"CANCELLED"}
        return {"FINISHED"}


class AI_OT_remove_image(bpy.types.Operator):
    """删除一张附加图片"""
    bl_idname = "ai_agent.remove_image"
    bl_label = "删除图片"
    bl_description = "移除此参考图片"

    image_index: IntProperty(default=0)

    def execute(self, context):
        global _attached_images
        if 0 <= self.image_index < len(_attached_images):
            removed = _attached_images.pop(self.image_index)
            self.report({"INFO"}, f"已移除: {removed['name']}")
        return {"FINISHED"}


class AI_OT_clear_images(bpy.types.Operator):
    """清空所有附加图片"""
    bl_idname = "ai_agent.clear_images"
    bl_label = "清空图片"
    bl_description = "移除所有参考图片"

    def execute(self, context):
        global _attached_images
        count = len(_attached_images)
        _attached_images.clear()
        self.report({"INFO"}, f"已清空 {count} 张图片")
        return {"FINISHED"}


class AI_OT_view_code(bpy.types.Operator):
    """查看待执行代码"""
    bl_idname = "ai_agent.view_code"
    bl_label = "查看代码"
    bl_description = "查看即将执行的代码"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=500)

    def draw(self, context):
        layout = self.layout
        state = _agent_state

        if state["pending_step"]:
            layout.label(text=f"步骤: {state['pending_step']['description']}", icon="INFO")
        layout.separator()

        if state["pending_code"]:
            box = layout.box()
            # 显示代码（按行）
            lines = state["pending_code"].split('\n')
            for line in lines[:30]:  # 最多30行
                box.label(text=line[:80])
            if len(lines) > 30:
                box.label(text=f"... 还有 {len(lines) - 30} 行")

        layout.separator()
        row = layout.row(align=True)
        row.operator(AI_OT_confirm_code.bl_idname, text="执行", icon="PLAY")
        row.operator(AI_OT_reject_code.bl_idname, text="跳过", icon="FORWARD")


# ------------------------------------------------------------
#  Operator – 重置 Token 统计
# ------------------------------------------------------------

class AI_OT_clear_cache(bpy.types.Operator):
    bl_idname = "ai_agent.clear_cache"
    bl_label = "清空缓存"
    bl_description = "清空本地磁盘缓存（计划缓存 + 响应缓存），不重置统计"

    def execute(self, context):
        _cache_clear_all()
        stats = _cache_get_all_stats()
        self.report({"INFO"}, "已清空全部本地缓存")
        return {"FINISHED"}


class AI_OT_reset_stats(bpy.types.Operator):
    bl_idname = "ai_agent.reset_stats"
    bl_label = "重置统计"
    bl_description = "重置 Token 统计和缓存"

    def execute(self, context):
        reset_token_stats()
        self.report({"INFO"}, "已重置统计和缓存")
        return {"FINISHED"}


# ------------------------------------------------------------
#  Operator – 弹出日志对话框
# ------------------------------------------------------------

class AI_OT_popup_window(bpy.types.Operator):
    bl_idname = "ai_agent.popup_window"
    bl_label = "查看完整日志"
    bl_description = "在弹出窗口中查看完整日志"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=500)

    def draw(self, context):
        layout = self.layout
        state = _agent_state

        # 状态
        phase_labels = {
            "idle": "空闲",
            "starting": "启动中...",
            "rag": "RAG 收集上下文...",
            "planning": "规划中...",
            "executing": "执行中...",
            "verifying": "验证中...",
            "done": "已完成",
            "stopped": "已停止",
            "error": "出错",
        }
        status = phase_labels.get(state["phase"], state["phase"])
        layout.label(text=f"状态: {status}", icon="INFO")
        layout.separator()

        # 计划
        if state["plan"] and "steps" in state["plan"]:
            box = layout.box()
            box.label(text="执行计划", icon="PRESET")
            analysis = state["plan"].get("analysis", "")
            if analysis:
                box.label(text=analysis[:80])
            for s in state["plan"]["steps"]:
                box.label(text=f"  {s['id']}. {s['description'][:60]}")

        # 日志
        if state["logs"]:
            box = layout.box()
            box.label(text=f"日志 ({len(state['logs'])} 条)", icon="TEXT")
            # 显示所有日志
            for msg in state["logs"]:
                row = box.row()
                display = msg[:70] + "..." if len(msg) > 70 else msg
                row.label(text=display)


# ------------------------------------------------------------
#  弹出菜单 Operators
# ------------------------------------------------------------

class AI_OT_examples_popup(bpy.types.Operator):
    """示例库弹出菜单"""
    bl_idname = "ai_agent.examples_popup"
    bl_label = "示例库"
    bl_description = "管理示例库"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=300)

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.ai_agent

        layout.label(text="示例库", icon="BOOKMARKS")
        layout.separator()

        col = layout.column(align=True)

        # 添加示例的两种方式 + 设置按钮
        row = col.row(align=True)
        if OperationRecorder.is_recording():
            row.operator(AI_OT_record_stop.bl_idname, text="停止录制", icon="SNAP_FACE")
            row.operator(AI_OT_record_save.bl_idname, text="保存", icon="FILE_TICK")
            row.operator(AI_OT_examples_settings.bl_idname, text="", icon="PREFERENCES")
            rec_data = OperationRecorder.get_recording_data()
            col.label(text=f"已录制 {len(rec_data['operations'])} 步")
        else:
            row.operator(AI_OT_record_start.bl_idname, text="录制", icon="REC")
            row.operator(AI_OT_save_scene_example.bl_idname, text="场景", icon="SCENE_DATA")
            row.operator(AI_OT_examples_settings.bl_idname, text="", icon="PREFERENCES")

        col.separator()

        # 示例列表
        examples = ExamplesLibrary.list_examples()
        if examples:
            col.label(text=f"已保存 {len(examples)} 个示例:")
            for ex in examples[:6]:
                row = col.row(align=True)
                # 区分类型图标
                icon = "SCENE_DATA" if "_scene" in ex.get("filename", "") else "FILE_TEXT"
                goal_display = ex['goal'][:20] + "..." if len(ex['goal']) > 20 else ex['goal']
                row.label(text=f"• {goal_display}", icon=icon)
                op = row.operator(AI_OT_example_delete.bl_idname, text="", icon="X")
                op.filepath = ex['filepath']
            if len(examples) > 6:
                col.operator(AI_OT_examples_manage.bl_idname, text=f"管理全部 ({len(examples)})", icon="PRESET")
        else:
            col.label(text="暂无示例", icon="INFO")
            col.label(text="可录制操作或保存当前场景")


class AI_OT_more_menu(bpy.types.Operator):
    """设置菜单"""
    bl_idname = "ai_agent.more_menu"
    bl_label = "设置"
    bl_description = "API设置和统计"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=320)

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.ai_agent
        prefs = get_api_settings()  # 从 Preferences 读取 API 设置
        state = _agent_state

        # ---- API 设置 ----
        box = layout.box()
        box.label(text="API 设置 (自动保存)", icon="PREFERENCES")
        col = box.column(align=True)
        col.enabled = not state["running"]

        # 提供商选择
        col.prop(prefs, "api_provider", text="提供商")

        # 仅自定义模式显示 Base URL
        if prefs.api_provider == "custom":
            col.prop(prefs, "api_base_url", text="API 地址")
            # 显示智能补全后的完整 URL
            full_url = _build_api_url("custom", prefs.api_base_url.strip())
            if full_url and prefs.api_base_url.strip():
                col.label(text=f"→ {full_url}", icon="URL")

        col.prop(prefs, "api_key")

        # 模型选择：预设提供商显示推荐模型
        provider = prefs.api_provider
        if provider != "custom" and provider in API_PROVIDERS:
            config = API_PROVIDERS[provider]
            models = config.get("models", [])
            if models:
                col.label(text=f"推荐: {', '.join(models[:3])}", icon="INFO")
        col.prop(prefs, "model_id")
        col.prop(prefs, "max_tokens", slider=True)

        # 保存设置按钮
        col.separator()
        col.operator(AI_OT_save_settings.bl_idname, text="保存设置", icon="FILE_TICK")

        # ---- Token 统计 ----
        box = layout.box()
        box.label(text="Token 统计", icon="GRAPH")
        col = box.column(align=True)
        stats = _get_session_stats()

        row = col.row()
        row.label(text=f"总计: {stats['total_tokens']}")
        row.label(text=f"请求: {stats['total_requests']}")

        # ── 本地磁盘缓存统计 ──
        col.separator()
        try:
            disk_stats = _cache_get_all_stats()
            plan_s = disk_stats["plan_cache"]
            resp_s = disk_stats["response_cache"]

            local_hits = stats.get("cache_hits", 0)
            total_attempts = local_hits + stats.get("cache_misses", 0)
            local_rate = (local_hits / total_attempts * 100) if total_attempts > 0 else 0
            col.label(text=f"本地缓存命中: {local_hits}次 ({local_rate:.1f}%)")
            col.label(text=f"  计划缓存: {plan_s['valid']}条有效 / {plan_s['total_hits']}次命中")
            col.label(text=f"  响应缓存: {resp_s['valid']}条有效 / 节省{resp_s['saved_tokens']}tokens")
            col.label(text=f"  磁盘占用: {disk_stats['total_size_kb']:.1f} KB")
        except Exception:
            local_hits = stats.get("cache_hits", 0)
            col.label(text=f"本地缓存: {local_hits}次")

        # ── API 服务端缓存统计（降低费用）──
        api_cache_hits = stats.get("api_cache_hits", 0)
        api_cache_read = stats.get("api_cache_read", 0)
        api_requests = stats['total_requests']
        api_rate = (api_cache_hits / api_requests * 100) if api_requests > 0 else 0
        if api_cache_hits > 0 or api_cache_read > 0:
            col.separator()
            col.label(text=f"API缓存: {api_cache_hits}次 ({api_rate:.1f}%)")
            col.label(text=f"  节省tokens: {api_cache_read}")

        col.separator()
        row = col.row(align=True)
        row.prop(prefs, "enable_local_cache", text="启用本地缓存", icon="FUND")
        row = col.row(align=True)
        row.prop(prefs, "enable_screenshot_verify", text="截图验证", icon="IMAGE_DATA")
        row = col.row(align=True)
        row.operator(AI_OT_clear_cache.bl_idname, text="清空缓存", icon="TRASH")
        row.operator(AI_OT_reset_stats.bl_idname, text="重置统计", icon="FILE_REFRESH")

        # ---- API 检测 ----
        box = layout.box()
        # ---- 项目偏好文件（类似 CLAUDE.md）----
        box = layout.box()
        box.label(text="项目偏好 (project_context.md)", icon="TEXT")
        col = box.column(align=True)
        if ProjectContext.has_content():
            col.label(text="✓ 已加载，将注入所有模式", icon="CHECKMARK")
        else:
            col.label(text="未配置（可选）", icon="INFO")
        col.label(text="写入命名规范/材质风格/项目惯例，Agent 自动读取")
        row = col.row(align=True)
        row.operator(AI_OT_edit_project_context.bl_idname, text="编辑偏好文件", icon="TEXT")
        row.operator(AI_OT_open_project_context.bl_idname, text="", icon="FILE_FOLDER")

        # ---- 版本信息（本地内省，替代联网爬虫）----
        box = layout.box()
        box.label(text="Blender 版本适配", icon="BLENDER")
        col = box.column(align=True)
        v_str = BlenderVersionInfo.get_version_string()
        col.label(text=f"当前版本: Blender {v_str}", icon="CHECKMARK")
        notes = BlenderVersionInfo.get_version_notes()
        if notes:
            col.label(text=f"版本适配提示: {len(notes)} 条，已自动注入")
        else:
            col.label(text="无特殊版本适配需求")
        col.label(text="（本地内省，无需联网）", icon="INFO")


# ------------------------------------------------------------
#  Panel – Agent UI (简洁版 - Cursor/Claude Code 风格)
# ------------------------------------------------------------

class AI_PT_agent(bpy.types.Panel):
    bl_label = "峰 の AI Agent"
    bl_idname = "AI_PT_agent"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "AI Agent"

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.ai_agent
        state = _agent_state

        # ========== 顶部工具栏 ==========
        header = layout.row(align=True)

        # 左侧：示例库
        header.operator(AI_OT_examples_popup.bl_idname, text="", icon="BOOKMARKS")

        header.separator()

        # 中间：会话管理（点击弹出列表）
        current = _get_current_session()
        header.operator(AI_OT_session_list.bl_idname, text=current.name[:15], icon="COLLAPSEMENU")
        header.operator(AI_OT_session_new.bl_idname, text="", icon="ADD")

        header.separator()

        # 右侧：设置
        header.operator(AI_OT_more_menu.bl_idname, text="", icon="PREFERENCES")

        # ========== 输入区域（放在上面） ==========
        input_box = layout.box()

        row = input_box.row(align=True)
        row.enabled = not state["running"]
        row.prop(settings, "goal", text="")

        # 图片附件按钮行
        img_row = input_box.row(align=True)
        img_row.enabled = not state["running"]
        img_row.operator(AI_OT_attach_image.bl_idname, text="", icon="IMAGE_DATA")
        img_row.operator(AI_OT_paste_image.bl_idname, text="", icon="PASTEDOWN")
        if _attached_images:
            img_row.operator(AI_OT_clear_images.bl_idname, text="", icon="TRASH")
            img_row.label(text=f"{len(_attached_images)} 张图片")

        # 显示已附加的图片列表
        if _attached_images:
            for i, img in enumerate(_attached_images):
                r = input_box.row(align=True)
                r.enabled = not state["running"]
                name_display = img["name"][:25] + "..." if len(img["name"]) > 25 else img["name"]
                r.label(text=f"  📎 {name_display}", icon="FILE_IMAGE")
                op = r.operator(AI_OT_remove_image.bl_idname, text="", icon="X")
                op.image_index = i

        row = input_box.row(align=True)
        row.scale_y = 1.3

        if state["running"]:
            row.operator(AI_OT_agent_stop.bl_idname, text="停止", icon="PAUSE")
        else:
            # 模式选择 + 发送按钮
            sub = row.row(align=True)
            sub.prop(settings, "run_mode", text="")
            row.operator(AI_OT_agent_run.bl_idname, text="发送", icon="PLAY")
            row.operator(AI_OT_agent_clear.bl_idname, text="", icon="X")

        # ========== 录制状态（如果正在录制） ==========
        if OperationRecorder.is_recording():
            rec_box = layout.box()
            rec_box.alert = True
            row = rec_box.row()
            row.label(text="● 正在录制", icon="REC")
            rec_data = OperationRecorder.get_recording_data()
            row.label(text=f"{len(rec_data['operations'])} 步")

            row = rec_box.row(align=True)
            row.operator(AI_OT_record_stop.bl_idname, text="取消", icon="CANCEL")
            row.operator(AI_OT_record_save.bl_idname, text="保存示例", icon="FILE_TICK")

        # ========== 方案选择框 ==========
        if state.get("pending_alternatives"):
            alts = state["pending_alternatives"]
            plan_box = layout.box()
            plan_box.alert = True
            plan_box.label(text="📋 请选择执行方案", icon="QUESTION")
            plan_box.separator()

            for i, alt in enumerate(alts):
                alt_box = plan_box.box()
                row = alt_box.row()
                name = alt.get("name", f"方案{i+1}")
                steps_count = len(alt.get("steps", []))
                row.label(text=f"{name} ({steps_count}步)", icon="PRESET")

                desc = alt.get("description", "")
                if desc:
                    desc_display = desc[:50] + "..." if len(desc) > 50 else desc
                    alt_box.label(text=desc_display)

                op = alt_box.operator(AI_OT_select_plan.bl_idname, text="选择此方案", icon="CHECKMARK")
                op.plan_index = i

        # ========== Ask 模式确认框 ==========
        if state["pending_code"]:
            confirm_box = layout.box()
            confirm_box.alert = True

            step = state["pending_step"]
            confirm_box.label(text="⚠️ 待确认执行", icon="QUESTION")
            if step:
                desc = step["description"][:45] + "..." if len(step["description"]) > 45 else step["description"]
                confirm_box.label(text=desc)

            row = confirm_box.row(align=True)
            row.scale_y = 1.2
            row.operator(AI_OT_confirm_code.bl_idname, text="执行", icon="PLAY")
            row.operator(AI_OT_view_code.bl_idname, text="查看", icon="TEXT")
            row.operator(AI_OT_reject_code.bl_idname, text="跳过", icon="FORWARD")

        # ========== 对话区域 ==========
        chat_box = layout.box()

        # 状态指示
        if state["running"]:
            phase_labels = {
                "starting": "启动中",
                "rag": "分析场景",
                "planning": "规划中",
                "executing": "执行中",
                "verifying": "验证中",
                "running": "Agent 运行中",
            }
            phase_text = phase_labels.get(state["phase"], "处理中")
            chat_box.label(text=f"⏳ {phase_text}...", icon="TIME")
        elif state["phase"] == "done":
            icon = "CHECKMARK" if state["success"] else "ERROR"
            text = "✅ 完成" if state["success"] else "⚠️ 需要检查"
            chat_box.label(text=text, icon=icon)
        elif state["phase"] in ("stopped", "error"):
            chat_box.label(text="已停止", icon="CANCEL")
        elif state["phase"] == "idle" and not state["logs"]:
            chat_box.label(text="输入指令开始...", icon="INFO")

        # 日志显示
        if state["logs"]:
            max_lines = 20
            recent = state["logs"][-max_lines:]
            for msg in recent:
                display = msg.strip()
                if display.startswith("="):
                    continue
                display = display[:60] + "..." if len(display) > 60 else display
                chat_box.label(text=display)

            if len(state["logs"]) > max_lines:
                chat_box.operator(AI_OT_popup_window.bl_idname, text=f"查看全部 ({len(state['logs'])}条)", icon="TEXT")


# ------------------------------------------------------------
#  示例库 Operators
# ------------------------------------------------------------

class AI_OT_examples_settings(bpy.types.Operator):
    """示例库设置"""
    bl_idname = "ai_agent.examples_settings"
    bl_label = "示例库设置"
    bl_description = "配置示例保存选项"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=300)

    def execute(self, context):
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        settings = context.window_manager.ai_agent

        layout.label(text="关键帧保存设置", icon="KEYFRAME")
        layout.separator()

        layout.prop(settings, "max_keyframes")
        layout.label(text="保存场景示例时，每条动画曲线")
        layout.label(text="最多保存的关键帧数量")

        layout.separator()

        layout.label(text="材质保存设置", icon="MATERIAL")
        layout.separator()

        layout.prop(settings, "max_materials_per_mesh")
        layout.prop(settings, "max_nodes_per_material")

        layout.separator()
        layout.separator()

        # 导入导出
        layout.label(text="导入 / 导出", icon="EXPORT")
        layout.separator()

        row = layout.row(align=True)
        row.operator(AI_OT_examples_import.bl_idname, text="导入", icon="IMPORT")
        row.operator(AI_OT_examples_export.bl_idname, text="导出", icon="EXPORT")


class AI_OT_examples_export(bpy.types.Operator):
    """导出示例库为 ZIP 压缩包"""
    bl_idname = "ai_agent.examples_export"
    bl_label = "导出示例库"
    bl_description = "将所有示例导出为 ZIP 压缩包"

    filepath: StringProperty(
        name="文件路径",
        subtype='FILE_PATH',
    )
    filename_ext = ".zip"

    filter_glob: StringProperty(
        default="*.zip",
        options={'HIDDEN'},
    )

    def invoke(self, context, event):
        from datetime import datetime
        self.filepath = f"ai_agent_examples_{datetime.now().strftime('%Y%m%d')}.zip"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        success, msg = ExamplesLibrary.export_examples(self.filepath)
        if success:
            self.report({"INFO"}, msg)
        else:
            self.report({"ERROR"}, msg)
        return {"FINISHED"} if success else {"CANCELLED"}


class AI_OT_examples_import(bpy.types.Operator):
    """从 ZIP 压缩包导入示例"""
    bl_idname = "ai_agent.examples_import"
    bl_label = "导入示例库"
    bl_description = "从 ZIP 压缩包导入示例"

    filepath: StringProperty(
        name="文件路径",
        subtype='FILE_PATH',
    )

    filter_glob: StringProperty(
        default="*.zip",
        options={'HIDDEN'},
    )

    overwrite: BoolProperty(
        name="覆盖已存在",
        description="覆盖同名的示例文件",
        default=False,
    )

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "overwrite")

    def execute(self, context):
        success, msg, count = ExamplesLibrary.import_examples(self.filepath, self.overwrite)
        if success:
            self.report({"INFO"}, msg)
        else:
            self.report({"ERROR"}, msg)
        return {"FINISHED"} if success else {"CANCELLED"}


class AI_OT_record_start(bpy.types.Operator):
    bl_idname = "ai_agent.record_start"
    bl_label = "开始录制"
    bl_description = "开始录制操作作为示例"

    def execute(self, context):
        settings = context.window_manager.ai_agent
        goal = settings.goal.strip()
        if not goal:
            self.report({"ERROR"}, "请先输入目标描述")
            return {"CANCELLED"}
        OperationRecorder.start_recording(goal)
        self.report({"INFO"}, f"开始录制: {goal}")
        return {"FINISHED"}


class AI_OT_save_scene_example(bpy.types.Operator):
    """保存当前场景作为示例"""
    bl_idname = "ai_agent.save_scene_example"
    bl_label = "保存场景示例"
    bl_description = "将当前场景状态保存为示例，供AI参考"

    example_name: StringProperty(
        name="示例名称",
        description="描述这个场景是什么",
        default="",
    )
    example_tags: StringProperty(
        name="标签",
        description="用逗号分隔，如: 建模,角色,场景",
        default="",
    )
    example_desc: StringProperty(
        name="说明",
        description="补充说明这个场景的特点",
        default="",
    )

    def invoke(self, context, event):
        settings = context.window_manager.ai_agent
        self.example_name = settings.goal.strip() or "当前场景"
        return context.window_manager.invoke_props_dialog(self, width=350)

    def draw(self, context):
        layout = self.layout
        layout.label(text=f"场景物体数: {len(bpy.data.objects)}", icon="SCENE_DATA")
        layout.separator()
        layout.prop(self, "example_name")
        layout.prop(self, "example_tags")
        layout.prop(self, "example_desc")

    def execute(self, context):
        name = self.example_name.strip()
        if not name:
            self.report({"ERROR"}, "请输入示例名称")
            return {"CANCELLED"}

        settings = context.window_manager.ai_agent
        tags = [t.strip() for t in self.example_tags.split(",") if t.strip()]

        filepath = ExamplesLibrary.save_scene_example(
            name=name,
            tags=tags,
            description=self.example_desc.strip(),
            max_keyframes=settings.max_keyframes,
            max_materials_per_mesh=settings.max_materials_per_mesh,
            max_nodes_per_material=settings.max_nodes_per_material,
        )
        self.report({"INFO"}, f"已保存场景示例: {name}")
        return {"FINISHED"}


class AI_OT_record_stop(bpy.types.Operator):
    bl_idname = "ai_agent.record_stop"
    bl_label = "停止录制"
    bl_description = "停止录制"

    def execute(self, context):
        OperationRecorder.stop_recording()
        self.report({"INFO"}, "已停止录制")
        return {"FINISHED"}


class AI_OT_record_save(bpy.types.Operator):
    bl_idname = "ai_agent.record_save"
    bl_label = "保存示例"
    bl_description = "保存录制的操作为示例"

    example_name: StringProperty(
        name="示例名称",
        description="给这个示例起个名字",
        default="",
    )
    example_tags: StringProperty(
        name="标签",
        description="用逗号分隔的标签，如: 建模,修改器,材质",
        default="",
    )

    def invoke(self, context, event):
        data = OperationRecorder.get_recording_data()
        if not data["operations"]:
            self.report({"WARNING"}, "没有录制到任何操作")
            return {"CANCELLED"}
        # 默认名称使用目标
        self.example_name = data["goal"][:50]
        return context.window_manager.invoke_props_dialog(self, width=400)

    def draw(self, context):
        layout = self.layout
        data = OperationRecorder.get_recording_data()

        layout.label(text=f"已录制 {len(data['operations'])} 个操作", icon="REC")
        layout.separator()
        layout.prop(self, "example_name")
        layout.prop(self, "example_tags")

    def execute(self, context):
        data = OperationRecorder.get_recording_data()
        if not data["operations"]:
            self.report({"WARNING"}, "没有录制到任何操作")
            return {"CANCELLED"}

        name = self.example_name.strip() or data["goal"]
        tags = [t.strip() for t in self.example_tags.split(",") if t.strip()]

        filepath = ExamplesLibrary.save_example(
            goal=name,
            operations=data["operations"],
            tags=tags,
            start_scene=data["start_scene"],
            end_scene=data["end_scene"],
        )
        OperationRecorder.clear()
        self.report({"INFO"}, f"已保存示例: {name}")
        return {"FINISHED"}


class AI_OT_example_delete(bpy.types.Operator):
    bl_idname = "ai_agent.example_delete"
    bl_label = "删除示例"
    bl_description = "删除此示例"

    filepath: StringProperty()

    def execute(self, context):
        if ExamplesLibrary.delete_example(self.filepath):
            self.report({"INFO"}, "已删除")
        else:
            self.report({"ERROR"}, "删除失败")
        return {"FINISHED"}


class AI_OT_examples_manage(bpy.types.Operator):
    bl_idname = "ai_agent.examples_manage"
    bl_label = "管理示例库"
    bl_description = "打开示例库管理窗口"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=450)

    def draw(self, context):
        layout = self.layout
        layout.label(text="示例库管理", icon="BOOKMARKS")
        layout.separator()

        examples = ExamplesLibrary.list_examples()
        if not examples:
            layout.label(text="暂无保存的示例")
            return

        for ex in examples:
            box = layout.box()
            row = box.row()
            row.label(text=ex['goal'][:40], icon="FILE_TEXT")

            col = box.column(align=True)
            col.label(text=f"步骤数: {ex['steps_count']}")
            col.label(text=f"创建: {ex['created'][:10]}")

            row = box.row()
            op = row.operator(AI_OT_example_delete.bl_idname, text="删除", icon="X")
            op.filepath = ex['filepath']


class AI_OT_add_step(bpy.types.Operator):
    bl_idname = "ai_agent.add_step"
    bl_label = "添加步骤"
    bl_description = "手动添加一个操作步骤到录制"

    code: StringProperty(name="代码", default="")
    description: StringProperty(name="描述", default="")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=400)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "description")
        layout.prop(self, "code")

    def execute(self, context):
        if not OperationRecorder.is_recording():
            self.report({"ERROR"}, "请先开始录制")
            return {"CANCELLED"}
        if not self.code.strip():
            self.report({"ERROR"}, "请输入代码")
            return {"CANCELLED"}

        OperationRecorder.add_operation("manual", self.code, self.description or "手动添加")
        self.report({"INFO"}, "已添加步骤")
        return {"FINISHED"}


# ------------------------------------------------------------
#  会话管理 Operators
# ------------------------------------------------------------

class AI_OT_session_new(bpy.types.Operator):
    bl_idname = "ai_agent.session_new"
    bl_label = "新建会话"
    bl_description = "创建一个新的对话会话"

    session_name: StringProperty(
        name="会话名称",
        default="",
    )

    def invoke(self, context, event):
        from datetime import datetime
        self.session_name = f"会话 {datetime.now().strftime('%m-%d %H:%M')}"
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "session_name")

    def execute(self, context):
        global _agent_state
        name = self.session_name.strip() or "新会话"

        # 保存当前会话
        _sync_state_to_session()
        SessionManager.save_current()

        # 创建新会话
        SessionManager.new_session(name)

        # 重置状态
        _agent_state = {
            "logs": [], "phase": "idle", "plan": None,
            "success": None, "running": False, "stop_requested": False,
            "pending_code": None, "pending_step": None, "pending_alternatives": None,
        }

        self.report({"INFO"}, f"已创建会话: {name}")
        return {"FINISHED"}


class AI_OT_session_list(bpy.types.Operator):
    """会话列表弹窗"""
    bl_idname = "ai_agent.session_list"
    bl_label = "会话列表"
    bl_description = "查看和切换会话"

    def execute(self, context):
        return context.window_manager.invoke_popup(self, width=350)

    def draw(self, context):
        layout = self.layout
        state = _agent_state

        layout.label(text="会话列表", icon="COLLAPSEMENU")
        layout.separator()

        sessions = SessionManager.list_sessions()
        current = _get_current_session()

        if not sessions:
            layout.label(text="暂无会话")
            return

        for sess in sessions[:12]:
            row = layout.row(align=True)

            is_current = sess["id"] == current.id
            icon = "RADIOBUT_ON" if is_current else "RADIOBUT_OFF"

            # 切换按钮
            sub = row.row(align=True)
            sub.enabled = not state["running"] and not is_current
            op = sub.operator(AI_OT_session_switch.bl_idname, text=sess["name"][:22], icon=icon)
            op.session_id = sess["id"]

            # 删除按钮
            if not is_current:
                op_del = row.operator(AI_OT_session_delete.bl_idname, text="", icon="X")
                op_del.session_id = sess["id"]


class AI_OT_session_switch(bpy.types.Operator):
    bl_idname = "ai_agent.session_switch"
    bl_label = "切换会话"
    bl_description = "切换到此会话"

    session_id: StringProperty()

    def execute(self, context):
        global _agent_state

        if _agent_state["running"]:
            self.report({"WARNING"}, "Agent 正在运行，请先停止")
            return {"CANCELLED"}

        # 保存当前会话
        _sync_state_to_session()
        SessionManager.save_current()

        # 切换会话
        SessionManager.switch_session(self.session_id)

        # 恢复状态
        _sync_session_to_state()

        # 强制刷新所有区域
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()

        session = _get_current_session()
        self.report({"INFO"}, f"已切换到: {session.name}")
        return {"FINISHED"}


class AI_OT_session_delete(bpy.types.Operator):
    bl_idname = "ai_agent.session_delete"
    bl_label = "删除会话"
    bl_description = "删除此会话"

    session_id: StringProperty()

    def execute(self, context):
        if SessionManager.delete_session(self.session_id):
            self.report({"INFO"}, "已删除会话")
        else:
            self.report({"ERROR"}, "删除失败")
        return {"FINISHED"}


# ------------------------------------------------------------
#  注册 / 注销
# ------------------------------------------------------------

classes = (
    AIAgentPreferences,
    AIAgentSettings,
    AI_OT_agent_run,
    AI_OT_agent_stop,
    AI_OT_agent_clear,
    AI_OT_update_api_cache,
    AI_OT_view_api_cache,
    AI_OT_save_settings,
    AI_OT_confirm_code,
    AI_OT_reject_code,
    AI_OT_select_plan,
    AI_OT_attach_image,
    AI_OT_paste_image,
    AI_OT_remove_image,
    AI_OT_clear_images,
    AI_OT_view_code,
    AI_OT_clear_cache,
    AI_OT_reset_stats,
    AI_OT_popup_window,
    AI_OT_examples_popup,
    AI_OT_examples_settings,
    AI_OT_examples_export,
    AI_OT_examples_import,
    AI_OT_more_menu,
    AI_OT_session_new,
    AI_OT_session_list,
    AI_OT_session_switch,
    AI_OT_session_delete,
    AI_OT_record_start,
    AI_OT_save_scene_example,
    AI_OT_record_stop,
    AI_OT_record_save,
    AI_OT_example_delete,
    AI_OT_examples_manage,
    AI_OT_add_step,
    AI_OT_edit_project_context,
    AI_OT_open_project_context,
    AI_PT_agent,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.ai_agent = bpy.props.PointerProperty(type=AIAgentSettings)

    # 使用 load_post handler 在启动完成后加载设置
    @bpy.app.handlers.persistent
    def load_settings_handler(dummy=None):
        print("[Settings] load_post handler 触发")
        try:
            _apply_user_settings()
        except Exception as e:
            print(f"[Settings] 加载失败: {e}")
            import traceback
            traceback.print_exc()

    # 注册 handler
    if load_settings_handler not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(load_settings_handler)

    # 同时也用 timer 立即尝试加载一次（针对插件重新加载的情况）
    def _delayed_load_settings():
        print("[Settings] Timer 触发加载")
        try:
            _apply_user_settings()
        except Exception as e:
            print(f"[Settings] Timer 加载失败: {e}")
        return None

    bpy.app.timers.register(_delayed_load_settings, first_interval=1.0)


# 保存 handler 引用以便注销
_load_settings_handler = None


def unregister():
    # 停止可能运行的 timer
    if bpy.app.timers.is_registered(_timer_callback):
        bpy.app.timers.unregister(_timer_callback)

    # 移除 handler
    for handler in bpy.app.handlers.load_post[:]:
        if hasattr(handler, '__name__') and 'load_settings' in handler.__name__:
            bpy.app.handlers.load_post.remove(handler)

    del bpy.types.WindowManager.ai_agent
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
