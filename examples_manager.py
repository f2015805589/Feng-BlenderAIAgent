# ------------------------------------------------------------
#  Examples Manager - 示例库管理 + 项目上下文记忆
# ------------------------------------------------------------
#  录制 Blender 用户操作，保存为 few-shot 示例供 LLM 参考
#  新增：ProjectContext — 类似 Claude Code 的 CLAUDE.md，
#        用户写入的项目偏好/惯例作为稳定 system prompt 前缀注入
# ------------------------------------------------------------

import bpy
import json
import os
from datetime import datetime


# 示例文件存储目录
def get_examples_dir():
    """获取示例文件目录"""
    addon_dir = os.path.dirname(os.path.realpath(__file__))
    examples_dir = os.path.join(addon_dir, "examples")
    if not os.path.exists(examples_dir):
        os.makedirs(examples_dir)
    return examples_dir


# ------------------------------------------------------------
#  Blender 操作记录器 - 监听真实用户操作
# ------------------------------------------------------------

class OperationRecorder:
    """记录 Blender 用户操作序列"""

    _instance = None
    _recording = False
    _operations = []
    _goal = ""
    _start_scene = None
    _last_op_count = 0
    _timer_running = False

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def start_recording(cls, goal: str):
        """开始记录"""
        inst = cls.get_instance()
        inst._recording = True
        inst._operations = []
        inst._goal = goal
        inst._start_scene = cls._capture_scene_snapshot()
        inst._last_op_count = len(bpy.context.window_manager.operators)

        # 启动定时器监听操作
        if not inst._timer_running:
            inst._timer_running = True
            bpy.app.timers.register(cls._check_new_operations, first_interval=0.5)

        print(f"[Recorder] 开始记录 Blender 操作: {goal}")

    @classmethod
    def stop_recording(cls):
        """停止记录"""
        inst = cls.get_instance()
        inst._recording = False
        inst._timer_running = False
        print(f"[Recorder] 停止记录，共 {len(inst._operations)} 个操作")

    @classmethod
    def is_recording(cls):
        return cls.get_instance()._recording

    @classmethod
    def _check_new_operations(cls):
        """定时检查是否有新操作（Timer 回调）"""
        inst = cls.get_instance()

        if not inst._recording:
            inst._timer_running = False
            return None  # 停止 timer

        try:
            # 获取操作历史
            ops = bpy.context.window_manager.operators
            current_count = len(ops)

            # 检测新操作
            if current_count > inst._last_op_count:
                for i in range(inst._last_op_count, current_count):
                    if i < len(ops):
                        op = ops[i]
                        cls._record_operator(op)
                inst._last_op_count = current_count

        except Exception as e:
            print(f"[Recorder] 检查操作时出错: {e}")

        return 0.3  # 每 0.3 秒检查一次

    @classmethod
    def _record_operator(cls, op):
        """记录单个操作符"""
        inst = cls.get_instance()

        # 获取操作符信息
        op_name = op.bl_idname if hasattr(op, 'bl_idname') else str(op)
        op_label = op.bl_label if hasattr(op, 'bl_label') else op_name

        # 尝试获取操作符的属性/参数
        props = {}
        try:
            # 获取操作符的 RNA 属性
            if hasattr(op, 'properties'):
                for prop in op.properties.bl_rna.properties:
                    if prop.identifier not in ('rna_type',):
                        try:
                            value = getattr(op.properties, prop.identifier)
                            # 转换为可序列化的值
                            value = cls._make_serializable(value)
                            if value is not None:
                                props[prop.identifier] = value
                        except Exception:
                            pass
        except Exception:
            pass

        # 生成对应的 Python 代码
        code = cls._generate_code(op_name, props)

        operation = {
            "step": len(inst._operations) + 1,
            "operator": op_name,
            "label": op_label,
            "properties": props,
            "code": code,
            "timestamp": datetime.now().isoformat(),
        }

        inst._operations.append(operation)
        print(f"[Recorder] 记录操作 #{len(inst._operations)}: {op_label} ({op_name})")

    @classmethod
    def _make_serializable(cls, value):
        """将 Blender 类型转换为可 JSON 序列化的类型"""
        if value is None:
            return None
        # Vector, Color, Euler, Quaternion 等
        if hasattr(value, 'to_list'):
            return value.to_list()
        if hasattr(value, 'to_tuple'):
            return list(value.to_tuple())
        # bpy_prop_array (如 location, rotation 等)
        if hasattr(value, '__iter__') and not isinstance(value, (str, dict)):
            try:
                return [cls._make_serializable(v) for v in value]
            except Exception:
                return None
        # 基本类型
        if isinstance(value, (bool, int, float, str)):
            return value
        # 枚举
        if hasattr(value, 'identifier'):
            return value.identifier
        # 其他尝试转字符串
        try:
            return str(value)
        except Exception:
            return None

    @classmethod
    def _generate_code(cls, op_name: str, props: dict) -> str:
        """根据操作符生成 Python 代码"""
        # 将 bl_idname 转换为 bpy.ops 调用格式
        # 例如: MESH_OT_primitive_cube_add -> bpy.ops.mesh.primitive_cube_add()
        parts = op_name.split('_OT_')
        if len(parts) == 2:
            module = parts[0].lower()
            func = parts[1].lower()
            op_call = f"bpy.ops.{module}.{func}"
        else:
            op_call = f"bpy.ops.{op_name.lower().replace('_ot_', '.')}"

        # 构建参数字符串
        if props:
            # 过滤掉默认值和不重要的参数
            filtered_props = {}
            for k, v in props.items():
                if v is not None and k not in ('bl_rna', 'rna_type'):
                    # 简化一些常见的默认值
                    if isinstance(v, bool) and not v:
                        continue
                    if isinstance(v, (list, tuple)) and all(x == 0 for x in v):
                        continue
                    filtered_props[k] = v

            if filtered_props:
                params = []
                for k, v in filtered_props.items():
                    if isinstance(v, str):
                        params.append(f'{k}="{v}"')
                    elif isinstance(v, (list, tuple)):
                        params.append(f'{k}={tuple(v)}')
                    else:
                        params.append(f'{k}={v}')
                return f"{op_call}({', '.join(params)})"

        return f"{op_call}()"

    @classmethod
    def add_operation(cls, op_type: str, code: str, description: str = ""):
        """手动添加一个操作记录"""
        if not cls.is_recording():
            return
        inst = cls.get_instance()
        inst._operations.append({
            "step": len(inst._operations) + 1,
            "operator": "MANUAL",
            "label": description or "手动添加",
            "properties": {},
            "code": code,
            "timestamp": datetime.now().isoformat(),
        })
        print(f"[Recorder] 手动添加操作 #{len(inst._operations)}: {description[:50]}")

    @classmethod
    def _capture_scene_snapshot(cls):
        """捕获当前场景快照（含材质信息）"""
        snapshot = {
            "objects": [],
            "object_count": len(bpy.data.objects),
        }
        for obj in bpy.data.objects:
            obj_info = {
                "name": obj.name,
                "type": obj.type,
                "location": list(obj.location),
            }
            # 记录材质名称
            if obj.data and hasattr(obj.data, 'materials'):
                mats = [m.name for m in obj.data.materials if m]
                if mats:
                    obj_info["materials"] = mats
            snapshot["objects"].append(obj_info)
        return snapshot

    @classmethod
    def get_recording_data(cls):
        """获取当前记录的数据"""
        inst = cls.get_instance()
        return {
            "goal": inst._goal,
            "operations": inst._operations.copy(),
            "start_scene": inst._start_scene,
            "end_scene": cls._capture_scene_snapshot(),
        }

    @classmethod
    def clear(cls):
        """清除记录"""
        inst = cls.get_instance()
        inst._recording = False
        inst._operations = []
        inst._goal = ""
        inst._start_scene = None
        inst._timer_running = False


# ------------------------------------------------------------
#  示例库管理
# ------------------------------------------------------------

class ExamplesLibrary:
    """管理保存的示例"""

    @staticmethod
    def save_example(goal: str, operations: list, tags: list = None,
                     start_scene: dict = None, end_scene: dict = None) -> str:
        """保存示例到文件"""
        examples_dir = get_examples_dir()

        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_goal = "".join(c if c.isalnum() or c in "_ " else "_" for c in goal[:30])
        filename = f"{timestamp}_{safe_goal}.json"
        filepath = os.path.join(examples_dir, filename)

        # 构建示例数据
        example = {
            "version": "1.0",
            "created": datetime.now().isoformat(),
            "goal": goal,
            "tags": tags or [],
            "start_scene": start_scene,
            "end_scene": end_scene,
            "steps": [],
        }

        # 转换操作为步骤
        for op in operations:
            example["steps"].append({
                "step": op.get("step", 0),
                "operator": op.get("operator", ""),
                "description": op.get("label", ""),
                "code": op.get("code", ""),
                "properties": op.get("properties", {}),
            })

        # 保存文件
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(example, f, ensure_ascii=False, indent=2)

        print(f"[Examples] 已保存示例: {filepath}")
        return filepath

    @staticmethod
    def load_example(filepath: str) -> dict:
        """加载单个示例"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Examples] 加载失败: {e}")
            return None

    @staticmethod
    def list_examples() -> list:
        """列出所有示例"""
        examples_dir = get_examples_dir()
        examples = []

        if not os.path.exists(examples_dir):
            return examples

        for filename in os.listdir(examples_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(examples_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)

                        # 处理 API 缓存文件
                        if filename == BlenderAPIChecker.API_CACHE_FILENAME:
                            examples.append({
                                "filename": filename,
                                "filepath": filepath,
                                "goal": f"🔧 Blender API (v{data.get('version', '?')})",
                                "tags": ["api", "system"],
                                "steps_count": 0,
                                "created": data.get("generated", ""),
                                "type": "api_cache",
                            })
                        else:
                            examples.append({
                                "filename": filename,
                                "filepath": filepath,
                                "goal": data.get("goal", ""),
                                "tags": data.get("tags", []),
                                "steps_count": len(data.get("steps", [])),
                                "created": data.get("created", ""),
                                "type": data.get("type", "recording"),
                            })
                except Exception:
                    pass

        # 按创建时间倒序
        examples.sort(key=lambda x: x.get("created", ""), reverse=True)
        return examples

    @staticmethod
    def delete_example(filepath: str) -> bool:
        """删除示例"""
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
                print(f"[Examples] 已删除: {filepath}")
                return True
        except Exception as e:
            print(f"[Examples] 删除失败: {e}")
        return False

    @staticmethod
    def search_examples(query: str, limit: int = 3) -> list:
        """搜索相关示例（基于关键词相似度匹配）"""
        all_examples = ExamplesLibrary.list_examples()
        if not all_examples:
            return []

        query_keywords = ExamplesLibrary._extract_keywords(query)
        if not query_keywords:
            return []

        scored = []
        for ex in all_examples:
            # 提取示例的关键词（目标 + 标签）
            ex_text = ex["goal"] + " " + " ".join(ex.get("tags", []))
            ex_keywords = ExamplesLibrary._extract_keywords(ex_text)

            # 计算相似度
            similarity = ExamplesLibrary._calculate_similarity(query_keywords, ex_keywords)

            if similarity > 0.15:  # 降低阈值，更容易匹配
                scored.append((similarity, ex))

        # 按相似度排序
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ex for _, ex in scored[:limit]]

    @staticmethod
    def _extract_keywords(text: str) -> set:
        """提取文本关键词"""
        import re
        text = text.lower()
        # 英文单词
        english = set(re.findall(r'[a-z]+', text))
        # 中文词组
        chinese_chars = re.findall(r'[\u4e00-\u9fff]+', text)
        chinese = set()
        for chars in chinese_chars:
            chinese.add(chars)
            for i in range(len(chars) - 1):
                chinese.add(chars[i:i+2])
        # 数字
        numbers = set(re.findall(r'\d+\.?\d*', text))
        return english | chinese | numbers

    @staticmethod
    def _calculate_similarity(kw1: set, kw2: set) -> float:
        """计算关键词相似度 (Jaccard)"""
        if not kw1 or not kw2:
            return 0.0
        intersection = len(kw1 & kw2)
        union = len(kw1 | kw2)
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def save_scene_example(name: str, tags: list = None, description: str = "",
                           max_keyframes: int = 100,
                           max_materials_per_mesh: int = 10,
                           max_nodes_per_material: int = 100) -> str:
        """保存当前场景状态作为示例（不需要录制操作）

        Args:
            name: 示例名称
            tags: 标签列表
            description: 描述
            max_keyframes: 每条曲线最多保存的关键帧数量，默认100
            max_materials_per_mesh: 每个网格最多保存的材质数量，默认10
            max_nodes_per_material: 每个材质最多保存的节点数量，默认100
        """
        import bpy
        examples_dir = get_examples_dir()

        # 捕获当前场景
        scene = bpy.context.scene
        scene_data = {
            "objects": [],
            "materials": [],
            "collections": [],
            "frame_range": [scene.frame_start, scene.frame_end],
            "frame_current": scene.frame_current,
            "render_settings": {
                "resolution_x": scene.render.resolution_x,
                "resolution_y": scene.render.resolution_y,
                "fps": scene.render.fps,
            },
        }

        for obj in bpy.data.objects:
            obj_data = {
                "name": obj.name,
                "type": obj.type,
                "location": list(obj.location),
                "rotation": list(obj.rotation_euler),
                "scale": list(obj.scale),
                "visible": obj.visible_get(),
                "parent": obj.parent.name if obj.parent else None,
            }

            # 记录材质（详细节点信息）
            if obj.data and hasattr(obj.data, 'materials'):
                obj_mats = []
                for m in list(obj.data.materials)[:max_materials_per_mesh]:
                    if m is None:
                        continue
                    mat_detail = {
                        "name": m.name,
                        "use_nodes": m.use_nodes,
                    }
                    if m.use_nodes and m.node_tree:
                        nodes_info = []
                        for node in list(m.node_tree.nodes)[:max_nodes_per_material]:
                            node_data = {"type": node.type, "name": node.name}
                            try:
                                if node.type == 'BSDF_PRINCIPLED':
                                    for inp_name in ['Base Color', 'Metallic', 'Roughness',
                                                     'IOR', 'Alpha', 'Specular IOR Level',
                                                     'Emission Color', 'Emission Strength',
                                                     'Transmission Weight', 'Coat Weight']:
                                        inp = node.inputs.get(inp_name)
                                        if inp and not inp.is_linked:
                                            val = inp.default_value
                                            if hasattr(val, '__iter__'):
                                                node_data[inp_name] = [round(v, 4) for v in val]
                                            else:
                                                node_data[inp_name] = round(val, 4) if isinstance(val, float) else val
                                elif node.type == 'TEX_IMAGE':
                                    if node.image:
                                        node_data["image"] = node.image.name
                                        node_data["image_path"] = node.image.filepath or ""
                                elif node.type == 'EMISSION':
                                    inp = node.inputs.get('Color')
                                    if inp and not inp.is_linked:
                                        node_data["color"] = [round(v, 4) for v in inp.default_value]
                                    inp_s = node.inputs.get('Strength')
                                    if inp_s and not inp_s.is_linked:
                                        node_data["strength"] = round(inp_s.default_value, 4)
                                elif node.type == 'MIX_SHADER':
                                    inp = node.inputs.get('Fac')
                                    if inp and not inp.is_linked:
                                        node_data["fac"] = round(inp.default_value, 4)
                                elif node.type in ('TEX_NOISE', 'TEX_VORONOI', 'TEX_WAVE', 'TEX_MUSGRAVE'):
                                    inp = node.inputs.get('Scale')
                                    if inp and not inp.is_linked:
                                        node_data["scale"] = round(inp.default_value, 4)
                                elif node.type == 'MAPPING':
                                    for inp_name in ['Location', 'Rotation', 'Scale']:
                                        inp = node.inputs.get(inp_name)
                                        if inp and not inp.is_linked:
                                            node_data[inp_name.lower()] = [round(v, 4) for v in inp.default_value]
                                elif node.type == 'VALTORGB':  # ColorRamp
                                    cr = node.color_ramp
                                    node_data["interpolation"] = cr.interpolation
                                    node_data["elements"] = [
                                        {"position": round(e.position, 4), "color": [round(c, 4) for c in e.color]}
                                        for e in cr.elements
                                    ]
                                elif node.type == 'MATH':
                                    node_data["operation"] = node.operation
                                elif node.type == 'BUMP':
                                    inp = node.inputs.get('Strength')
                                    if inp and not inp.is_linked:
                                        node_data["strength"] = round(inp.default_value, 4)
                                    inp_d = node.inputs.get('Distance')
                                    if inp_d and not inp_d.is_linked:
                                        node_data["distance"] = round(inp_d.default_value, 4)
                                elif node.type == 'NORMAL_MAP':
                                    inp = node.inputs.get('Strength')
                                    if inp and not inp.is_linked:
                                        node_data["strength"] = round(inp.default_value, 4)
                            except Exception:
                                pass
                            nodes_info.append(node_data)

                        mat_detail["nodes"] = nodes_info
                        mat_detail["node_count"] = len(m.node_tree.nodes)

                        # 记录节点连接
                        links_info = []
                        for link in m.node_tree.links:
                            links_info.append({
                                "from": f"{link.from_node.name}.{link.from_socket.name}",
                                "to": f"{link.to_node.name}.{link.to_socket.name}",
                            })
                        if links_info:
                            mat_detail["links"] = links_info

                    obj_mats.append(mat_detail)
                if obj_mats:
                    obj_data["materials"] = obj_mats

            # 记录修改器
            if hasattr(obj, 'modifiers') and obj.modifiers:
                obj_data["modifiers"] = []
                for m in obj.modifiers:
                    mod_info = {"name": m.name, "type": m.type}
                    # 记录常用修改器参数
                    if m.type == 'SUBSURF':
                        mod_info["levels"] = m.levels
                    elif m.type == 'ARRAY':
                        mod_info["count"] = m.count
                    elif m.type == 'MIRROR':
                        mod_info["use_axis"] = [m.use_axis[0], m.use_axis[1], m.use_axis[2]]
                    elif m.type == 'BEVEL':
                        mod_info["width"] = m.width
                        mod_info["segments"] = m.segments
                    obj_data["modifiers"].append(mod_info)

            # 记录约束
            if hasattr(obj, 'constraints') and obj.constraints:
                obj_data["constraints"] = [
                    {"name": c.name, "type": c.type}
                    for c in obj.constraints
                ]

            # 记录动画数据
            if obj.animation_data:
                anim_data = {}

                # Action（动作）
                if obj.animation_data.action:
                    action = obj.animation_data.action
                    anim_data["action"] = {
                        "name": action.name,
                        "frame_range": list(action.frame_range),
                    }
                    # 记录关键帧通道
                    fcurves = []
                    for fc in action.fcurves:
                        fcurve_info = {
                            "data_path": fc.data_path,
                            "array_index": fc.array_index,
                            "keyframe_count": len(fc.keyframe_points),
                        }
                        # 记录关键帧（根据 max_keyframes 设置）
                        if len(fc.keyframe_points) <= max_keyframes:
                            fcurve_info["keyframes"] = [
                                {"frame": kp.co[0], "value": kp.co[1], "interpolation": kp.interpolation}
                                for kp in fc.keyframe_points
                            ]
                        else:
                            # 超过限制时，均匀采样关键帧
                            step = len(fc.keyframe_points) // max_keyframes
                            fcurve_info["keyframes"] = [
                                {"frame": fc.keyframe_points[i].co[0], "value": fc.keyframe_points[i].co[1], "interpolation": fc.keyframe_points[i].interpolation}
                                for i in range(0, len(fc.keyframe_points), step)
                            ][:max_keyframes]
                            fcurve_info["sampled"] = True  # 标记为采样数据
                        fcurves.append(fcurve_info)
                    anim_data["fcurves"] = fcurves

                # NLA Tracks
                if obj.animation_data.nla_tracks:
                    anim_data["nla_tracks"] = [
                        {"name": track.name, "strips_count": len(track.strips)}
                        for track in obj.animation_data.nla_tracks
                    ]

                # Drivers
                if obj.animation_data.drivers:
                    anim_data["drivers_count"] = len(obj.animation_data.drivers)

                if anim_data:
                    obj_data["animation"] = anim_data

            # 记录网格数据（简要）
            if obj.type == 'MESH' and obj.data:
                obj_data["mesh_info"] = {
                    "vertices": len(obj.data.vertices),
                    "edges": len(obj.data.edges),
                    "polygons": len(obj.data.polygons),
                }

            # 记录骨架数据
            if obj.type == 'ARMATURE' and obj.data:
                obj_data["armature_info"] = {
                    "bones_count": len(obj.data.bones),
                    "bones": [b.name for b in obj.data.bones][:20],  # 最多20个骨骼名
                }

            # 记录灯光数据
            if obj.type == 'LIGHT' and obj.data:
                obj_data["light_info"] = {
                    "type": obj.data.type,
                    "energy": obj.data.energy,
                    "color": list(obj.data.color),
                }

            # 记录相机数据
            if obj.type == 'CAMERA' and obj.data:
                obj_data["camera_info"] = {
                    "type": obj.data.type,
                    "lens": obj.data.lens if obj.data.type == 'PERSP' else None,
                    "ortho_scale": obj.data.ortho_scale if obj.data.type == 'ORTHO' else None,
                }

            scene_data["objects"].append(obj_data)

        # 记录材质列表（详细节点信息）
        for mat in bpy.data.materials:
            mat_info = {
                "name": mat.name,
                "use_nodes": mat.use_nodes,
            }
            if mat.use_nodes and mat.node_tree:
                mat_info["node_count"] = len(mat.node_tree.nodes)
                # 记录节点详情（受限制）
                nodes_detail = []
                for node in list(mat.node_tree.nodes)[:max_nodes_per_material]:
                    nd = {"type": node.type, "name": node.name}
                    try:
                        if node.type == 'BSDF_PRINCIPLED':
                            for inp_name in ['Base Color', 'Metallic', 'Roughness',
                                             'IOR', 'Alpha', 'Emission Color', 'Emission Strength']:
                                inp = node.inputs.get(inp_name)
                                if inp and not inp.is_linked:
                                    val = inp.default_value
                                    if hasattr(val, '__iter__'):
                                        nd[inp_name] = [round(v, 4) for v in val]
                                    else:
                                        nd[inp_name] = round(val, 4) if isinstance(val, float) else val
                        elif node.type == 'TEX_IMAGE' and node.image:
                            nd["image"] = node.image.name
                    except Exception:
                        pass
                    nodes_detail.append(nd)
                mat_info["nodes"] = nodes_detail
                mat_info["node_types"] = list(set(n.type for n in mat.node_tree.nodes))[:10]
            scene_data["materials"].append(mat_info)

        # 记录集合
        for coll in bpy.data.collections:
            scene_data["collections"].append({
                "name": coll.name,
                "objects_count": len(coll.objects),
            })

        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c if c.isalnum() or c in "_ " else "_" for c in name[:30])
        filename = f"{timestamp}_{safe_name}_scene.json"
        filepath = os.path.join(examples_dir, filename)

        # 构建示例
        example = {
            "version": "1.1",  # 版本升级
            "type": "scene_snapshot",
            "created": datetime.now().isoformat(),
            "goal": name,
            "description": description,
            "tags": tags or [],
            "scene": scene_data,
            "steps": [],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(example, f, ensure_ascii=False, indent=2)

        print(f"[Examples] 已保存场景示例: {filepath}")
        return filepath

    @staticmethod
    def format_examples_for_prompt(examples: list) -> str:
        """将示例格式化为 LLM prompt"""
        if not examples:
            return ""

        lines = ["\n\n=== 参考示例 ==="]
        for i, ex_info in enumerate(examples, 1):
            ex = ExamplesLibrary.load_example(ex_info["filepath"])
            if not ex:
                continue

            lines.append(f"\n【示例 {i}】目标: {ex['goal']}")

            # 如果是场景快照，描述场景内容
            if ex.get("type") == "scene_snapshot":
                scene = ex.get("scene", {})

                # 帧范围
                if "frame_range" in scene:
                    lines.append(f"帧范围: {scene['frame_range'][0]}-{scene['frame_range'][1]}")

                # 物体列表
                objects = scene.get("objects", [])
                if objects:
                    lines.append(f"场景包含 {len(objects)} 个物体:")
                    for obj in objects[:10]:  # 增加到10个
                        obj_desc = f"  - {obj['name']} ({obj['type']})"
                        if obj.get('location'):
                            obj_desc += f" 位置:{[round(v, 2) for v in obj['location']]}"
                        if obj.get('rotation'):
                            obj_desc += f" 旋转:{[round(v, 2) for v in obj['rotation']]}"

                        # 动画信息 - 详细输出关键帧
                        if obj.get('animation'):
                            anim = obj['animation']
                            if anim.get('action'):
                                lines.append(obj_desc)
                                lines.append(f"    动画: {anim['action']['name']} (帧{anim['action']['frame_range']})")

                                # 输出关键帧详情
                                if anim.get('fcurves'):
                                    for fc in anim['fcurves'][:10]:  # 最多10条曲线
                                        fc_desc = f"      {fc['data_path']}"
                                        if fc.get('array_index') is not None:
                                            fc_desc += f"[{fc['array_index']}]"
                                        fc_desc += f": {fc['keyframe_count']}个关键帧"
                                        lines.append(fc_desc)

                                        # 输出具体关键帧数据
                                        if fc.get('keyframes'):
                                            kf_str = ", ".join([
                                                f"帧{int(kf['frame'])}={round(kf['value'], 3)}"
                                                for kf in fc['keyframes'][:8]
                                            ])
                                            lines.append(f"        [{kf_str}]")
                                continue

                        # 骨架信息
                        if obj.get('armature_info'):
                            obj_desc += f" [{obj['armature_info']['bones_count']}骨骼]"

                        # 修改器
                        if obj.get('modifiers'):
                            mod_names = [m['type'] for m in obj['modifiers']]
                            obj_desc += f" 修改器:{mod_names}"

                        # 材质信息
                        if obj.get('materials'):
                            mats = obj['materials']
                            if isinstance(mats, list) and mats:
                                if isinstance(mats[0], str):
                                    # 旧格式：只有名称列表
                                    obj_desc += f" 材质:{mats}"
                                elif isinstance(mats[0], dict):
                                    # 新格式：详细材质信息
                                    mat_names = [m.get('name', '?') for m in mats]
                                    obj_desc += f" 材质:{mat_names}"

                        lines.append(obj_desc)

                        # 输出材质节点详情（新格式）
                        if obj.get('materials') and isinstance(obj['materials'], list):
                            for mat in obj['materials']:
                                if not isinstance(mat, dict) or not mat.get('nodes'):
                                    continue
                                lines.append(f"    材质 '{mat['name']}' 节点:")
                                for nd in mat['nodes'][:8]:
                                    nd_desc = f"      {nd['type']}"
                                    if nd['type'] == 'BSDF_PRINCIPLED':
                                        params = []
                                        if 'Base Color' in nd:
                                            params.append(f"颜色={nd['Base Color']}")
                                        if 'Metallic' in nd:
                                            params.append(f"金属度={nd['Metallic']}")
                                        if 'Roughness' in nd:
                                            params.append(f"粗糙度={nd['Roughness']}")
                                        if 'Emission Strength' in nd and nd['Emission Strength'] > 0:
                                            params.append(f"发光={nd['Emission Strength']}")
                                        if params:
                                            nd_desc += f" [{', '.join(params)}]"
                                    elif nd['type'] == 'TEX_IMAGE' and nd.get('image'):
                                        nd_desc += f" [{nd['image']}]"
                                    elif nd['type'] == 'EMISSION':
                                        if nd.get('color'):
                                            nd_desc += f" [颜色={nd['color']}"
                                        if nd.get('strength'):
                                            nd_desc += f", 强度={nd['strength']}]"
                                    lines.append(nd_desc)
                                if mat.get('links'):
                                    lines.append(f"      连接: {len(mat['links'])}条")
                                    for lk in mat['links'][:6]:
                                        lines.append(f"        {lk['from']} → {lk['to']}")

                # 说明
                if ex.get("description"):
                    lines.append(f"说明: {ex['description']}")

            else:
                # 操作录制类型，显示步骤
                for step in ex.get("steps", []):
                    desc = step.get('description', step.get('operator', ''))
                    lines.append(f"步骤 {step['step']}: {desc}")
                    if step.get("code"):
                        lines.append(f"```python\n{step['code']}\n```")

        return "\n".join(lines)

    @staticmethod
    def export_examples(export_path: str) -> tuple:
        """导出所有示例为 ZIP 压缩包

        Args:
            export_path: 导出的 ZIP 文件路径

        Returns:
            (success: bool, message: str)
        """
        import zipfile

        examples_dir = get_examples_dir()
        examples = ExamplesLibrary.list_examples()

        if not examples:
            return False, "示例库为空，无内容可导出"

        try:
            with zipfile.ZipFile(export_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                for ex in examples:
                    filepath = ex['filepath']
                    filename = ex['filename']
                    if os.path.exists(filepath):
                        zf.write(filepath, filename)

            return True, f"已导出 {len(examples)} 个示例到 {export_path}"
        except Exception as e:
            return False, f"导出失败: {str(e)}"

    @staticmethod
    def import_examples(import_path: str, overwrite: bool = False) -> tuple:
        """从 ZIP 压缩包导入示例

        Args:
            import_path: ZIP 文件路径
            overwrite: 是否覆盖同名文件

        Returns:
            (success: bool, message: str, imported_count: int)
        """
        import zipfile

        if not os.path.exists(import_path):
            return False, "文件不存在", 0

        if not zipfile.is_zipfile(import_path):
            return False, "不是有效的 ZIP 文件", 0

        examples_dir = get_examples_dir()
        imported = 0
        skipped = 0

        try:
            with zipfile.ZipFile(import_path, 'r') as zf:
                for filename in zf.namelist():
                    # 只导入 JSON 文件
                    if not filename.endswith('.json'):
                        continue

                    # 安全检查：防止路径遍历攻击
                    if '..' in filename or filename.startswith('/'):
                        continue

                    target_path = os.path.join(examples_dir, os.path.basename(filename))

                    # 检查是否已存在
                    if os.path.exists(target_path) and not overwrite:
                        skipped += 1
                        continue

                    # 解压文件
                    with zf.open(filename) as src:
                        content = src.read()
                        # 验证是否为有效 JSON
                        try:
                            json.loads(content.decode('utf-8'))
                        except json.JSONDecodeError:
                            continue

                        with open(target_path, 'wb') as dst:
                            dst.write(content)
                        imported += 1

            msg = f"已导入 {imported} 个示例"
            if skipped > 0:
                msg += f"，跳过 {skipped} 个已存在的文件"
            return True, msg, imported

        except Exception as e:
            return False, f"导入失败: {str(e)}", imported


# ------------------------------------------------------------
#  Blender API 检测器 - 联网获取并缓存 API 信息
# ------------------------------------------------------------

class BlenderAPIChecker:
    """联网检测 Blender Python API，生成本地缓存供 Agent 参考"""

    API_CACHE_FILENAME = "blender-api.json"

    # Blender 官方 API 文档基础 URL
    BLENDER_API_BASE = "https://docs.blender.org/api/current"

    # 核心模块列表
    CORE_MODULES = [
        "bpy.ops.mesh",
        "bpy.ops.object",
        "bpy.ops.transform",
        "bpy.ops.view3d",
        "bpy.ops.render",
        "bpy.ops.material",
        "bpy.ops.uv",
        "bpy.ops.curve",
        "bpy.ops.armature",
        "bpy.ops.anim",
        "bpy.ops.action",
        "bpy.ops.nla",
        "bpy.ops.node",
        "bpy.ops.outliner",
        "bpy.ops.screen",
        "bpy.ops.wm",
    ]

    @classmethod
    def get_cache_path(cls) -> str:
        """获取 API 缓存文件路径"""
        return os.path.join(get_examples_dir(), cls.API_CACHE_FILENAME)

    @classmethod
    def get_blender_version(cls) -> str:
        """获取当前 Blender 版本"""
        import bpy
        return f"{bpy.app.version[0]}.{bpy.app.version[1]}.{bpy.app.version[2]}"

    @classmethod
    def get_local_api_info(cls) -> dict:
        """从本地 Blender 实例获取可用的 API 信息（不联网）"""
        import bpy
        import inspect

        api_info = {
            "version": cls.get_blender_version(),
            "generated": datetime.now().isoformat(),
            "source": "local_introspection",
            "modules": {},
            "deprecated": [],
            "new_in_version": [],
        }

        # 遍历 bpy.ops 的子模块
        for module_name in cls.CORE_MODULES:
            try:
                parts = module_name.split(".")
                if len(parts) >= 3 and parts[0] == "bpy" and parts[1] == "ops":
                    submodule_name = parts[2]
                    submodule = getattr(bpy.ops, submodule_name, None)
                    if submodule is None:
                        continue

                    operators = []
                    # 获取该子模块下的所有操作符
                    for op_name in dir(submodule):
                        if op_name.startswith("_"):
                            continue
                        try:
                            op = getattr(submodule, op_name)
                            op_info = {
                                "name": op_name,
                                "idname": f"{submodule_name.upper()}_OT_{op_name}",
                                "call": f"bpy.ops.{submodule_name}.{op_name}()",
                            }
                            # 尝试获取文档字符串
                            if hasattr(op, "__doc__") and op.__doc__:
                                doc = op.__doc__
                                # 提取第一行作为描述
                                first_line = doc.split("\n")[0].strip()
                                if first_line:
                                    op_info["description"] = first_line[:200]
                            # 尝试获取参数（通过 rna）
                            try:
                                if hasattr(op, "get_rna_type"):
                                    rna = op.get_rna_type()
                                    if rna and hasattr(rna, "properties"):
                                        params = []
                                        for prop in rna.properties:
                                            if prop.identifier not in ("rna_type",):
                                                param_info = {
                                                    "name": prop.identifier,
                                                    "type": prop.type,
                                                }
                                                if hasattr(prop, "default"):
                                                    try:
                                                        param_info["default"] = str(prop.default)
                                                    except:
                                                        pass
                                                params.append(param_info)
                                        if params:
                                            op_info["parameters"] = params
                            except Exception:
                                pass

                            operators.append(op_info)
                        except Exception:
                            continue

                    if operators:
                        api_info["modules"][module_name] = {
                            "operators": operators,
                            "count": len(operators),
                        }
            except Exception as e:
                print(f"[APIChecker] 解析模块 {module_name} 失败: {e}")
                continue

        # 添加常用的 bpy.data 类型
        api_info["data_types"] = cls._get_data_types()

        # 添加常用的 bpy.context 属性
        api_info["context_attrs"] = cls._get_context_attrs()

        return api_info

    @classmethod
    def _get_data_types(cls) -> list:
        """获取 bpy.data 中的数据类型"""
        import bpy
        data_types = []
        for attr in dir(bpy.data):
            if attr.startswith("_"):
                continue
            try:
                obj = getattr(bpy.data, attr)
                if hasattr(obj, "__iter__"):
                    data_types.append({
                        "name": attr,
                        "type": type(obj).__name__,
                    })
            except Exception:
                pass
        return data_types

    @classmethod
    def _get_context_attrs(cls) -> list:
        """获取 bpy.context 的常用属性"""
        import bpy
        context_attrs = []
        common_attrs = [
            "active_object", "selected_objects", "scene", "view_layer",
            "collection", "mode", "area", "region", "space_data",
            "window", "screen", "blend_data", "preferences",
        ]
        for attr in common_attrs:
            try:
                if hasattr(bpy.context, attr):
                    context_attrs.append({"name": attr, "available": True})
                else:
                    context_attrs.append({"name": attr, "available": False})
            except Exception:
                context_attrs.append({"name": attr, "available": False})
        return context_attrs

    @classmethod
    def fetch_online_api(cls, timeout: int = 30) -> dict:
        """从 Blender 官方文档联网获取 API 信息"""
        import urllib.request
        import urllib.error
        import ssl
        import re

        api_info = {
            "version": cls.get_blender_version(),
            "generated": datetime.now().isoformat(),
            "source": "online_docs",
            "modules": {},
            "fetch_errors": [],
        }

        ctx = ssl.create_default_context()

        for module_name in cls.CORE_MODULES:
            try:
                # 构建文档 URL
                # 例如: bpy.ops.mesh -> https://docs.blender.org/api/current/bpy.ops.mesh.html
                doc_url = f"{cls.BLENDER_API_BASE}/{module_name}.html"

                req = urllib.request.Request(
                    doc_url,
                    headers={"User-Agent": "Blender-AI-Agent/1.0"}
                )

                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    html = resp.read().decode("utf-8")

                # 解析 HTML 提取操作符信息
                operators = cls._parse_api_html(html, module_name)
                if operators:
                    api_info["modules"][module_name] = {
                        "operators": operators,
                        "count": len(operators),
                        "doc_url": doc_url,
                    }

            except urllib.error.HTTPError as e:
                api_info["fetch_errors"].append(f"{module_name}: HTTP {e.code}")
            except urllib.error.URLError as e:
                api_info["fetch_errors"].append(f"{module_name}: {str(e.reason)}")
            except Exception as e:
                api_info["fetch_errors"].append(f"{module_name}: {str(e)}")

        return api_info

    @classmethod
    def _parse_api_html(cls, html: str, module_name: str) -> list:
        """解析 Blender API 文档 HTML，提取操作符信息"""
        import re
        operators = []

        # 匹配操作符定义，例如: <dt id="bpy.ops.mesh.primitive_cube_add">
        pattern = r'<dt[^>]*id="([^"]+)"[^>]*>.*?<code[^>]*>([^<]+)</code>'
        matches = re.findall(pattern, html, re.DOTALL)

        for op_id, op_signature in matches:
            if not op_id.startswith(module_name):
                continue

            op_name = op_id.replace(module_name + ".", "")
            op_info = {
                "name": op_name,
                "idname": op_id,
                "signature": op_signature.strip()[:300],
            }

            # 尝试提取描述（在 <dd> 标签中）
            desc_pattern = rf'<dt[^>]*id="{re.escape(op_id)}".*?</dt>\s*<dd>(.*?)</dd>'
            desc_match = re.search(desc_pattern, html, re.DOTALL)
            if desc_match:
                desc_html = desc_match.group(1)
                # 移除 HTML 标签
                desc_text = re.sub(r'<[^>]+>', '', desc_html)
                desc_text = desc_text.strip()[:200]
                if desc_text:
                    op_info["description"] = desc_text

            operators.append(op_info)

        return operators

    @classmethod
    def update_api_cache(cls, use_online: bool = True) -> tuple:
        """更新 API 缓存

        Args:
            use_online: 是否尝试联网获取（失败则回退到本地）

        Returns:
            (success: bool, message: str)
        """
        try:
            if use_online:
                print("[APIChecker] 正在联网获取 Blender API 文档...")
                api_info = cls.fetch_online_api(timeout=30)
                if api_info.get("fetch_errors") and len(api_info.get("modules", {})) == 0:
                    # 联网完全失败，回退到本地
                    print("[APIChecker] 联网失败，使用本地 API 信息")
                    api_info = cls.get_local_api_info()
            else:
                api_info = cls.get_local_api_info()

            # 合并本地信息（确保有完整的 API 数据）
            local_info = cls.get_local_api_info()
            for module_name, module_data in local_info.get("modules", {}).items():
                if module_name not in api_info.get("modules", {}):
                    api_info.setdefault("modules", {})[module_name] = module_data

            # 添加本地数据类型和上下文信息
            api_info["data_types"] = local_info.get("data_types", [])
            api_info["context_attrs"] = local_info.get("context_attrs", [])

            # 检测 MCP 兼容性
            api_info["mcp_compatibility"] = cls._check_mcp_compatibility()

            # 保存到文件
            cache_path = cls.get_cache_path()
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(api_info, f, ensure_ascii=False, indent=2)

            module_count = len(api_info.get("modules", {}))
            op_count = sum(m.get("count", 0) for m in api_info.get("modules", {}).values())

            return True, f"已更新 API 缓存: {module_count} 个模块, {op_count} 个操作符"

        except Exception as e:
            return False, f"更新 API 缓存失败: {str(e)}"

    @classmethod
    def _check_mcp_compatibility(cls) -> dict:
        """检测 MCP 工具与当前 Blender 版本的兼容性"""
        import bpy

        compatibility = {
            "blender_version": cls.get_blender_version(),
            "checked": datetime.now().isoformat(),
            "issues": [],
            "recommendations": [],
        }

        # 检测常用 API 是否可用
        checks = [
            ("bpy.ops.mesh.primitive_cube_add", "添加立方体"),
            ("bpy.ops.mesh.primitive_uv_sphere_add", "添加球体"),
            ("bpy.ops.object.modifier_add", "添加修改器"),
            ("bpy.ops.material.new", "新建材质"),
            ("bpy.ops.node.add_node", "添加节点"),
            ("bpy.ops.anim.keyframe_insert", "插入关键帧"),
            ("bpy.ops.transform.translate", "移动变换"),
            ("bpy.ops.transform.rotate", "旋转变换"),
            ("bpy.ops.transform.resize", "缩放变换"),
        ]

        for api_path, desc in checks:
            try:
                parts = api_path.split(".")
                obj = bpy
                for part in parts[1:]:
                    obj = getattr(obj, part)
                # API 存在
            except AttributeError:
                compatibility["issues"].append({
                    "api": api_path,
                    "description": desc,
                    "status": "not_found",
                    "message": f"API {api_path} 在当前版本不可用",
                })

        # 检测 Blender 4.x 的 API 变化
        version = bpy.app.version
        if version[0] >= 4:
            # Blender 4.0+ 的一些变化
            compatibility["recommendations"].append({
                "note": "Blender 4.0+ 使用新的 Principled BSDF 输入名称",
                "old": "Specular",
                "new": "Specular IOR Level",
            })
            compatibility["recommendations"].append({
                "note": "Blender 4.0+ 材质预览使用 EEVEE Next",
                "suggestion": "使用 scene.render.engine = 'BLENDER_EEVEE_NEXT'",
            })

        if version[0] >= 4 and version[1] >= 2:
            # Blender 4.2+ 的变化
            compatibility["recommendations"].append({
                "note": "Blender 4.2+ 扩展系统变化",
                "suggestion": "插件现在使用 extensions 目录",
            })

        return compatibility

    @classmethod
    def load_api_cache(cls) -> dict:
        """加载 API 缓存"""
        cache_path = cls.get_cache_path()
        if not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    @classmethod
    def get_api_summary_for_prompt(cls) -> str:
        """生成 API 摘要供 LLM 参考"""
        api_info = cls.load_api_cache()
        if not api_info:
            return ""

        lines = [f"\n=== Blender API 参考 (v{api_info.get('version', '?')}) ==="]

        # MCP 兼容性问题
        compat = api_info.get("mcp_compatibility", {})
        if compat.get("issues"):
            lines.append("\n⚠ API 兼容性问题:")
            for issue in compat["issues"]:
                lines.append(f"  - {issue['description']}: {issue['message']}")

        if compat.get("recommendations"):
            lines.append("\n💡 版本建议:")
            for rec in compat["recommendations"]:
                lines.append(f"  - {rec['note']}")
                if rec.get("suggestion"):
                    lines.append(f"    建议: {rec['suggestion']}")

        # 可用操作符摘要
        modules = api_info.get("modules", {})
        if modules:
            lines.append(f"\n可用模块 ({len(modules)} 个):")
            for mod_name, mod_data in list(modules.items())[:10]:
                lines.append(f"  - {mod_name}: {mod_data.get('count', 0)} 个操作符")

        return "\n".join(lines)

    @classmethod
    def is_cache_valid(cls, max_age_days: int = 7) -> bool:
        """检查缓存是否有效（未过期且版本匹配）"""
        api_info = cls.load_api_cache()
        if not api_info:
            return False

        # 检查版本是否匹配
        if api_info.get("version") != cls.get_blender_version():
            return False

        # 检查是否过期
        try:
            generated = datetime.fromisoformat(api_info.get("generated", ""))
            age = datetime.now() - generated
            if age.days > max_age_days:
                return False
        except Exception:
            return False

        return True


# ------------------------------------------------------------
#  ProjectContext — 类似 CLAUDE.md 的用户记忆/偏好文件
# ------------------------------------------------------------
#  用途：用户在此写入项目惯例、命名规范、风格偏好等，
#        Agent 启动时自动注入 system prompt（稳定前缀）。
#
#  对比 few-shot 示例的优势：
#    - 不消耗大量 tokens（只注入核心偏好，不是完整代码）
#    - 跨会话持久（每次 Agent 启动都会读取）
#    - 用户可自由编辑（纯文本 Markdown）
#    - 对 Agentic Loop 和经典模式都生效
# ------------------------------------------------------------

DEFAULT_PROJECT_CONTEXT = """\
# Blender 项目偏好（由 AI Agent 读取）

## 命名规范
<!-- 在此写你的物体命名习惯，例如：
- 网格物体用大驼峰：TreeTrunk、RockA
- 材质用 Mat_ 前缀：Mat_Wood、Mat_Metal
- 骨骼用 rig_ 前缀
-->

## 单位与尺寸
<!-- 例如：
- 场景单位：米（默认）
- 人物身高参考：1.75m
- 建筑天花板高度：2.8m
-->

## 材质风格
<!-- 例如：
- 默认使用 Principled BSDF
- 金属材质：Metallic=1.0, Roughness=0.3
- 玻璃：Transmission=1.0, IOR=1.45
-->

## 常用集合结构
<!-- 例如：
- Scene_Objects：主要场景物体
- Lights：所有灯光
- Cameras：所有相机
-->

## 其他偏好
<!-- 在此补充任何对 Agent 有用的项目信息 -->
"""


class ProjectContext:
    """
    用户项目上下文/偏好文件管理。
    文件路径：addon/project_context.md

    类似 Claude Code 的 CLAUDE.md：
    - 用户手动维护的项目惯例和偏好
    - 每次 Agent 启动时自动注入 system prompt 稳定前缀
    - Agentic Loop 和经典模式都生效
    """

    FILENAME = "project_context.md"

    @classmethod
    def get_path(cls) -> str:
        addon_dir = os.path.dirname(os.path.realpath(__file__))
        return os.path.join(addon_dir, cls.FILENAME)

    @classmethod
    def exists(cls) -> bool:
        return os.path.exists(cls.get_path())

    @classmethod
    def read(cls) -> str:
        """读取项目上下文内容"""
        path = cls.get_path()
        if not os.path.exists(path):
            return ""
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            # 过滤掉 HTML 注释（用户的说明性注释）
            import re
            content = re.sub(r'<!--.*?-->', '', content, flags=re.DOTALL)
            # 过滤掉空行过多
            content = re.sub(r'\n{3,}', '\n\n', content)
            return content.strip()
        except Exception as e:
            print(f"[ProjectContext] 读取失败: {e}")
            return ""

    @classmethod
    def read_raw(cls) -> str:
        """读取原始内容（含注释，用于编辑器显示）"""
        path = cls.get_path()
        if not os.path.exists(path):
            return DEFAULT_PROJECT_CONTEXT
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return DEFAULT_PROJECT_CONTEXT

    @classmethod
    def write(cls, content: str):
        """写入项目上下文"""
        try:
            with open(cls.get_path(), "w", encoding="utf-8") as f:
                f.write(content)
            print(f"[ProjectContext] 已保存: {cls.get_path()}")
        except Exception as e:
            print(f"[ProjectContext] 写入失败: {e}")

    @classmethod
    def ensure_default(cls):
        """如果文件不存在，创建默认模板"""
        if not cls.exists():
            cls.write(DEFAULT_PROJECT_CONTEXT)
            print(f"[ProjectContext] 已创建默认模板: {cls.get_path()}")

    @classmethod
    def get_prompt_section(cls) -> str:
        """
        获取注入 system prompt 的内容。
        返回空字符串表示无需注入。
        """
        content = cls.read()
        if not content:
            return ""
        # 检查是否只剩标题（用户没有填写实际内容）
        lines = [l.strip() for l in content.split('\n') if l.strip()]
        non_header = [l for l in lines if not l.startswith('#')]
        if not non_header:
            return ""  # 只有标题，没有实际内容，不注入
        return f"\n\n## 项目偏好与惯例\n{content}"

    @classmethod
    def has_content(cls) -> bool:
        """检查是否有有效内容"""
        return bool(cls.get_prompt_section())


# ------------------------------------------------------------
#  BlenderVersionInfo — 本地内省版本适配信息（替代联网爬虫）
# ------------------------------------------------------------
#  原 BlenderAPIChecker 联网爬 docs.blender.org 的问题：
#    1. HTML 结构随时变，解析脆弱
#    2. LLM 训练数据已包含 bpy API，无需外部提示
#    3. 联网在某些环境下不可用（防火墙/离线）
#    4. 爬取时间长，阻塞 Agent 启动
#
#  新方案：只做本地内省 + 版本特异性提示（真正有用的信息）
# ------------------------------------------------------------

class BlenderVersionInfo:
    """
    本地 Blender 版本信息内省。
    只提取真正有价值的版本特异性信息注入 system prompt。
    """

    _cache: dict = {}  # 进程级缓存，避免重复内省

    @classmethod
    def get_version_tuple(cls) -> tuple:
        return bpy.app.version  # (major, minor, patch)

    @classmethod
    def get_version_string(cls) -> str:
        v = bpy.app.version
        return f"{v[0]}.{v[1]}.{v[2]}"

    @classmethod
    def get_version_notes(cls) -> str:
        """
        获取当前版本的重要 API 变化提示。
        这是真正有价值的信息：LLM 可能知道旧 API，但不知道你用的是哪个版本。
        """
        v = bpy.app.version
        notes = []

        if v >= (4, 0, 0):
            notes.append("Principled BSDF: 'Specular' 改名为 'Specular IOR Level'")
            notes.append("渲染引擎: EEVEE 升级为 EEVEE Next，使用 'BLENDER_EEVEE_NEXT'")
            notes.append("材质: 'Transmission' 改名为 'Transmission Weight'")

        if v >= (4, 1, 0):
            notes.append("节点: 部分着色器节点输入顺序有变化，建议用 node.inputs.get('名称') 而非索引")

        if v >= (4, 2, 0):
            notes.append("插件系统: 使用扩展（extensions）系统，目录结构有变化")
            notes.append("Light Linking: 灯光关联功能可用")

        if v >= (4, 3, 0):
            notes.append("Principled BSDF: 新增 'Sheen Roughness' 输入")

        return notes

    @classmethod
    def get_available_render_engines(cls) -> list:
        """获取当前可用的渲染引擎（基于版本判断）"""
        v = bpy.app.version
        if v >= (4, 0, 0):
            return ["BLENDER_EEVEE_NEXT", "CYCLES", "BLENDER_WORKBENCH"]
        return ["BLENDER_EEVEE", "CYCLES", "BLENDER_WORKBENCH"]

    @classmethod
    def get_context_summary(cls) -> dict:
        """获取完整上下文摘要（带进程级缓存）"""
        if cls._cache:
            return cls._cache

        v = bpy.app.version
        summary = {
            "version": cls.get_version_string(),
            "version_tuple": v,
            "render_engines": cls.get_available_render_engines(),
            "version_notes": cls.get_version_notes(),
            "python_version": f"{bpy.app.version_cycle}",
        }

        # 检测已安装的关键插件
        available_addons = []
        check_addons = ["node_wrangler", "looptools", "extra_mesh_objects",
                        "animation_nodes", "rigify", "io_scene_fbx"]
        for addon in check_addons:
            try:
                if addon in bpy.context.preferences.addons:
                    available_addons.append(addon)
            except Exception:
                pass
        summary["available_addons"] = available_addons

        cls._cache = summary
        return summary

    @classmethod
    def get_prompt_section(cls) -> str:
        """
        生成注入 system prompt 的版本信息段落。
        只包含真正有价值的版本特异性信息，不包含 LLM 已知的通用 API。
        """
        info = cls.get_context_summary()
        v_str = info["version"]
        notes = info.get("version_notes", [])
        engines = info.get("render_engines", [])
        addons = info.get("available_addons", [])

        lines = [f"\n\n## 当前 Blender 环境 (v{v_str})"]
        lines.append(f"渲染引擎: {', '.join(engines)}")

        if notes:
            lines.append("\n版本特异性 API 变化（重要）：")
            for note in notes:
                lines.append(f"  - {note}")

        if addons:
            lines.append(f"\n已启用插件: {', '.join(addons)}")

        return "\n".join(lines)

    @classmethod
    def invalidate_cache(cls):
        cls._cache = {}

