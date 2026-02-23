# ------------------------------------------------------------
#  MCP Tools - Blender AI Agent 工具集
# ------------------------------------------------------------
#  包含: RAG场景上下文收集 / 代码执行器 / 验证工具 / MCP工具注册
# ------------------------------------------------------------

import bpy
import math
import json
import io
import contextlib


# ------------------------------------------------------------
#  代码执行器 (开放环境，支持完整 Blender Python API)
# ------------------------------------------------------------

class MinimalCodeExecutor:
    """在 Blender 中执行 Python 代码 — 开放环境，预导入常用模块"""

    @classmethod
    def execute(cls, code: str):
        if not code.strip():
            return [], "Empty code"

        logs = []
        stdout_capture = io.StringIO()

        def custom_log(msg):
            logs.append(f"[执行] {msg}")

        # 构建开放的执行环境
        exec_globals = {
            '__builtins__': __builtins__,
            # Blender 核心
            'bpy': bpy,
            'C': bpy.context,
            'D': bpy.data,
            'O': bpy.ops,
            # 数学
            'math': math,
            # 预导入常用模块（LLM 代码中也可以自行 import）
            'bmesh': __import__('bmesh'),
            'mathutils': __import__('mathutils'),
            'Vector': __import__('mathutils').Vector,
            'Matrix': __import__('mathutils').Matrix,
            'Euler': __import__('mathutils').Euler,
            'Quaternion': __import__('mathutils').Quaternion,
            'Color': __import__('mathutils').Color,
            'random': __import__('random'),
            'json': __import__('json'),
            'colorsys': __import__('colorsys'),
            'os': __import__('os'),
            # 工具函数
            'log': custom_log,
        }

        try:
            with contextlib.redirect_stdout(stdout_capture):
                exec(code, exec_globals)

            # 捕获 print 输出
            printed = stdout_capture.getvalue()
            if printed.strip():
                for line in printed.strip().split('\n'):
                    logs.append(f"[print] {line}")

            if not logs:
                logs.append("[执行] 代码执行完成")
            return logs, "Success"
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            # 取最后几行有用的 traceback
            tb_lines = tb.strip().split('\n')
            short_tb = '\n'.join(tb_lines[-3:]) if len(tb_lines) > 3 else tb
            error_msg = f"Error: {type(e).__name__}: {str(e)}"
            logs.append(f"[错误] {error_msg}")
            logs.append(f"[traceback] {short_tb}")
            return logs, error_msg


# ------------------------------------------------------------
#  RAG - 场景上下文收集
# ------------------------------------------------------------

class BlenderRAG:
    """从当前 Blender 场景收集上下文信息，供 Agent 决策使用"""

    @staticmethod
    def get_mesh_info(obj) -> dict:
        """获取网格详细信息（顶点、面、边、问题检测）"""
        if obj.type != 'MESH' or obj.data is None:
            return None

        mesh = obj.data
        info = {
            "vertices": len(mesh.vertices),
            "edges": len(mesh.edges),
            "faces": len(mesh.polygons),
            "has_ngons": False,
            "has_tris": False,
            "has_quads": False,
            "loose_verts": 0,
            "loose_edges": 0,
            "non_manifold_edges": 0,
            "doubles_possible": False,
        }

        # 分析面类型
        for poly in mesh.polygons:
            vert_count = len(poly.vertices)
            if vert_count == 3:
                info["has_tris"] = True
            elif vert_count == 4:
                info["has_quads"] = True
            else:
                info["has_ngons"] = True

        # 检测松散顶点和边（需要 bmesh 更准确，这里用简单方法）
        vert_used = set()
        for poly in mesh.polygons:
            for v in poly.vertices:
                vert_used.add(v)
        info["loose_verts"] = len(mesh.vertices) - len(vert_used)

        # 检测可能的重复顶点（距离很近的顶点）
        if len(mesh.vertices) > 0 and len(mesh.vertices) < 10000:
            from mathutils import Vector
            verts = [v.co.copy() for v in mesh.vertices]
            threshold = 0.0001
            for i, v1 in enumerate(verts[:min(100, len(verts))]):  # 只检查前100个
                for v2 in verts[i+1:i+10]:  # 只检查附近的
                    if (v1 - v2).length < threshold:
                        info["doubles_possible"] = True
                        break
                if info["doubles_possible"]:
                    break

        return info

    @staticmethod
    def _get_material_detail(mat) -> dict:
        """获取材质节点详细信息"""
        mat_info = {
            "name": mat.name,
            "use_nodes": mat.use_nodes,
        }
        if not mat.use_nodes or not mat.node_tree:
            return mat_info

        nodes_info = []
        for node in mat.node_tree.nodes:
            node_data = {"type": node.type, "name": node.name}
            try:
                if node.type == 'BSDF_PRINCIPLED':
                    for inp_name in ['Base Color', 'Metallic', 'Roughness',
                                     'IOR', 'Alpha', 'Specular IOR Level',
                                     'Emission Color', 'Emission Strength']:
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
                elif node.type == 'EMISSION':
                    inp = node.inputs.get('Color')
                    if inp and not inp.is_linked:
                        node_data["color"] = [round(v, 4) for v in inp.default_value]
                    inp_s = node.inputs.get('Strength')
                    if inp_s and not inp_s.is_linked:
                        node_data["strength"] = round(inp_s.default_value, 4)
            except Exception:
                pass
            nodes_info.append(node_data)

        mat_info["nodes"] = nodes_info
        return mat_info

    @staticmethod
    def _get_modifier_info(obj) -> list:
        """获取物体修改器信息"""
        if not obj.modifiers:
            return []
        mods = []
        for mod in obj.modifiers:
            mod_info = {"name": mod.name, "type": mod.type}
            try:
                if mod.type == 'SUBSURF':
                    mod_info["levels"] = mod.levels
                    mod_info["render_levels"] = mod.render_levels
                elif mod.type == 'ARRAY':
                    mod_info["count"] = mod.count
                elif mod.type == 'MIRROR':
                    mod_info["use_axis"] = [mod.use_axis[0], mod.use_axis[1], mod.use_axis[2]]
                elif mod.type == 'SOLIDIFY':
                    mod_info["thickness"] = round(mod.thickness, 4)
                elif mod.type == 'BEVEL':
                    mod_info["width"] = round(mod.width, 4)
                    mod_info["segments"] = mod.segments
                elif mod.type == 'BOOLEAN':
                    mod_info["operation"] = mod.operation
                    if mod.object:
                        mod_info["object"] = mod.object.name
                elif mod.type == 'ARMATURE':
                    if mod.object:
                        mod_info["object"] = mod.object.name
                elif mod.type == 'SHRINKWRAP':
                    if mod.target:
                        mod_info["target"] = mod.target.name
            except Exception:
                pass
            mods.append(mod_info)
        return mods

    @staticmethod
    def _get_animation_info(obj) -> dict:
        """获取物体动画信息"""
        if not obj.animation_data or not obj.animation_data.action:
            return None
        action = obj.animation_data.action
        return {
            "action_name": action.name,
            "frame_range": [int(action.frame_range[0]), int(action.frame_range[1])],
            "fcurves_count": len(action.fcurves),
            "animated_properties": list(set(fc.data_path for fc in action.fcurves)),
        }

    @staticmethod
    def get_scene_context() -> dict:
        """收集场景完整上下文（结构化数据）- 线程安全版本"""
        scene = bpy.data.scenes[0] if bpy.data.scenes else None

        ctx = {
            "scene_name": scene.name if scene else "Unknown",
            "render_engine": scene.render.engine if scene else "BLENDER_EEVEE",
            "frame_current": scene.frame_current if scene else 1,
            "frame_start": scene.frame_start if scene else 1,
            "frame_end": scene.frame_end if scene else 250,
            "fps": scene.render.fps if scene else 24,
            "objects": [],
            "materials": [],
            "collections": [],
            "active_object": None,
            "selected_objects": [],
            "camera": None,
            "world": None,
        }

        for obj in bpy.data.objects:
            mats = []
            if hasattr(obj, 'data') and obj.data and hasattr(obj.data, 'materials'):
                mats = [m.name for m in obj.data.materials if m]

            obj_info = {
                "name": obj.name,
                "type": obj.type,
                "location": [round(v, 4) for v in obj.location],
                "rotation": [round(v, 4) for v in obj.rotation_euler],
                "scale": [round(v, 4) for v in obj.scale],
                "visible": obj.visible_get() if hasattr(obj, 'visible_get') else True,
                "materials": mats,
            }

            # 网格详细信息
            if obj.type == 'MESH':
                try:
                    mesh_info = BlenderRAG.get_mesh_info(obj)
                    if mesh_info:
                        obj_info["mesh"] = mesh_info
                except Exception:
                    pass

            # 修改器信息
            try:
                mods = BlenderRAG._get_modifier_info(obj)
                if mods:
                    obj_info["modifiers"] = mods
            except Exception:
                pass

            # 动画信息
            try:
                anim = BlenderRAG._get_animation_info(obj)
                if anim:
                    obj_info["animation"] = anim
            except Exception:
                pass

            # 约束信息
            if obj.constraints:
                obj_info["constraints"] = [
                    {"name": c.name, "type": c.type} for c in obj.constraints
                ]

            # 父子关系
            if obj.parent:
                obj_info["parent"] = obj.parent.name
            children = [c.name for c in obj.children]
            if children:
                obj_info["children"] = children

            ctx["objects"].append(obj_info)

        # 材质详细信息
        for mat in bpy.data.materials:
            ctx["materials"].append(BlenderRAG._get_material_detail(mat))

        for col in bpy.data.collections:
            ctx["collections"].append({
                "name": col.name,
                "objects": [o.name for o in col.objects],
            })

        # active_object / selected_objects（线程中可能失败）
        try:
            if bpy.context and hasattr(bpy.context, 'active_object') and bpy.context.active_object:
                ctx["active_object"] = bpy.context.active_object.name
            if bpy.context and hasattr(bpy.context, 'selected_objects'):
                ctx["selected_objects"] = [o.name for o in bpy.context.selected_objects]
        except Exception:
            pass

        # 相机
        if scene and scene.camera:
            cam = scene.camera
            cam_info = {
                "name": cam.name,
                "location": [round(v, 4) for v in cam.location],
            }
            if cam.data:
                cam_info["lens"] = round(cam.data.lens, 2)
                cam_info["type"] = cam.data.type  # PERSP / ORTHO / PANO
            ctx["camera"] = cam_info

        # 世界环境
        if scene and scene.world:
            world_info = {
                "name": scene.world.name,
                "use_nodes": scene.world.use_nodes,
            }
            if scene.world.use_nodes and scene.world.node_tree:
                bg_node = scene.world.node_tree.nodes.get("Background")
                if bg_node:
                    color_inp = bg_node.inputs.get("Color")
                    if color_inp and not color_inp.is_linked:
                        world_info["bg_color"] = [round(v, 4) for v in color_inp.default_value]
                    strength_inp = bg_node.inputs.get("Strength")
                    if strength_inp and not strength_inp.is_linked:
                        world_info["bg_strength"] = round(strength_inp.default_value, 4)
            ctx["world"] = world_info

        return ctx

    @staticmethod
    def get_object_info_text(name: str) -> str:
        """获取单个物体的详细信息文本"""
        obj = bpy.data.objects.get(name)
        if not obj:
            return f"物体 '{name}' 不存在"

        lines = [f"=== 物体详情: {obj.name} ==="]
        lines.append(f"类型: {obj.type}")
        lines.append(f"位置: ({obj.location.x:.4f}, {obj.location.y:.4f}, {obj.location.z:.4f})")
        lines.append(f"旋转: ({obj.rotation_euler.x:.4f}, {obj.rotation_euler.y:.4f}, {obj.rotation_euler.z:.4f})")
        lines.append(f"缩放: ({obj.scale.x:.4f}, {obj.scale.y:.4f}, {obj.scale.z:.4f})")
        lines.append(f"可见: {obj.visible_get() if hasattr(obj, 'visible_get') else True}")

        # 尺寸 (bounding box)
        if hasattr(obj, 'dimensions'):
            d = obj.dimensions
            lines.append(f"尺寸: ({d.x:.4f}, {d.y:.4f}, {d.z:.4f})")

        # 世界包围盒
        if hasattr(obj, 'bound_box') and obj.bound_box:
            bb = [obj.matrix_world @ __import__('mathutils').Vector(corner) for corner in obj.bound_box]
            min_co = [min(v[i] for v in bb) for i in range(3)]
            max_co = [max(v[i] for v in bb) for i in range(3)]
            lines.append(f"世界包围盒: min=({min_co[0]:.3f}, {min_co[1]:.3f}, {min_co[2]:.3f}) "
                         f"max=({max_co[0]:.3f}, {max_co[1]:.3f}, {max_co[2]:.3f})")

        # 父子关系
        if obj.parent:
            lines.append(f"父级: {obj.parent.name}")
        children = [c.name for c in obj.children]
        if children:
            lines.append(f"子级: {', '.join(children)}")

        # 网格信息
        if obj.type == 'MESH':
            mesh_info = BlenderRAG.get_mesh_info(obj)
            if mesh_info:
                lines.append(f"网格: {mesh_info['vertices']}顶点, {mesh_info['edges']}边, {mesh_info['faces']}面")

        # 材质
        if hasattr(obj, 'data') and obj.data and hasattr(obj.data, 'materials'):
            mats = [m.name for m in obj.data.materials if m]
            if mats:
                lines.append(f"材质: {', '.join(mats)}")
                for mat_name in mats:
                    mat = bpy.data.materials.get(mat_name)
                    if mat:
                        detail = BlenderRAG._get_material_detail(mat)
                        if detail.get("nodes"):
                            for n in detail["nodes"]:
                                if n["type"] == "BSDF_PRINCIPLED":
                                    params = []
                                    for k in ["Base Color", "Metallic", "Roughness", "Emission Strength"]:
                                        if k in n:
                                            params.append(f"{k}={n[k]}")
                                    if params:
                                        lines.append(f"  {mat_name}: {', '.join(params)}")

        # 修改器
        mods = BlenderRAG._get_modifier_info(obj)
        if mods:
            lines.append(f"修改器: {', '.join(m['name'] + '(' + m['type'] + ')' for m in mods)}")

        # 约束
        if obj.constraints:
            lines.append(f"约束: {', '.join(c.name + '(' + c.type + ')' for c in obj.constraints)}")

        # 动画
        anim = BlenderRAG._get_animation_info(obj)
        if anim:
            lines.append(f"动画: {anim['action_name']} 帧{anim['frame_range'][0]}-{anim['frame_range'][1]} "
                         f"({anim['fcurves_count']}条曲线)")

        return "\n".join(lines)

    @staticmethod
    def get_scene_context_text() -> str:
        """将场景上下文转为自然语言描述（发送给 LLM）"""
        ctx = BlenderRAG.get_scene_context()
        lines = [
            f"=== Blender 场景: {ctx['scene_name']} ===",
            f"渲染引擎: {ctx['render_engine']}  帧: {ctx['frame_current']} (范围 {ctx['frame_start']}-{ctx['frame_end']}, {ctx['fps']}fps)",
            "",
            f"--- 物体 ({len(ctx['objects'])}个) ---",
        ]
        if ctx["objects"]:
            for o in ctx["objects"]:
                loc = f"({o['location'][0]}, {o['location'][1]}, {o['location'][2]})"
                scale = f"({o['scale'][0]}, {o['scale'][1]}, {o['scale'][2]})"
                lines.append(f"  • {o['name']} [{o['type']}] 位置={loc} 缩放={scale} 可见={o['visible']}")

                if o.get("parent"):
                    lines.append(f"    父级: {o['parent']}")
                if o.get("children"):
                    lines.append(f"    子级: {', '.join(o['children'])}")

                if o["materials"]:
                    lines.append(f"    材质: {', '.join(o['materials'])}")

                # 修改器
                if "modifiers" in o:
                    mod_strs = []
                    for mod in o["modifiers"]:
                        extra = ""
                        if mod["type"] == "SUBSURF":
                            extra = f" lv={mod.get('levels', '?')}"
                        elif mod["type"] == "ARRAY":
                            extra = f" count={mod.get('count', '?')}"
                        elif mod["type"] == "BEVEL":
                            extra = f" w={mod.get('width', '?')} seg={mod.get('segments', '?')}"
                        mod_strs.append(f"{mod['name']}({mod['type']}{extra})")
                    lines.append(f"    修改器: {', '.join(mod_strs)}")

                # 约束
                if "constraints" in o:
                    c_strs = [f"{c['name']}({c['type']})" for c in o["constraints"]]
                    lines.append(f"    约束: {', '.join(c_strs)}")

                # 网格
                if "mesh" in o:
                    m = o["mesh"]
                    lines.append(f"    网格: {m['vertices']}顶点, {m['edges']}边, {m['faces']}面")
                    face_types = []
                    if m["has_tris"]:
                        face_types.append("三角面")
                    if m["has_quads"]:
                        face_types.append("四边面")
                    if m["has_ngons"]:
                        face_types.append("多边面")
                    if face_types:
                        lines.append(f"    面类型: {', '.join(face_types)}")
                    problems = []
                    if m["loose_verts"] > 0:
                        problems.append(f"松散顶点:{m['loose_verts']}")
                    if m["doubles_possible"]:
                        problems.append("可能有重复顶点")
                    if m["non_manifold_edges"] > 0:
                        problems.append(f"非流形边:{m['non_manifold_edges']}")
                    if problems:
                        lines.append(f"    ⚠ 问题: {', '.join(problems)}")

                # 动画
                if "animation" in o:
                    a = o["animation"]
                    lines.append(f"    动画: {a['action_name']} 帧{a['frame_range'][0]}-{a['frame_range'][1]} "
                                 f"({a['fcurves_count']}条曲线, 属性: {', '.join(a['animated_properties'])})")
        else:
            lines.append("  (空场景)")

        # 材质详情
        if ctx["materials"]:
            lines.append(f"\n--- 材质 ({len(ctx['materials'])}个) ---")
            for m in ctx["materials"]:
                node_desc = ""
                if m.get("nodes"):
                    node_types = [n["type"] for n in m["nodes"]]
                    node_desc = f" 节点: {', '.join(node_types)}"
                    # 显示 Principled BSDF 关键参数
                    for n in m["nodes"]:
                        if n["type"] == "BSDF_PRINCIPLED":
                            params = []
                            if "Base Color" in n:
                                params.append(f"颜色={n['Base Color']}")
                            if "Metallic" in n:
                                params.append(f"金属度={n['Metallic']}")
                            if "Roughness" in n:
                                params.append(f"粗糙度={n['Roughness']}")
                            if params:
                                node_desc += f" [{', '.join(params)}]"
                lines.append(f"  • {m['name']} (节点={'是' if m['use_nodes'] else '否'}{node_desc})")

        # 世界环境
        if ctx.get("world"):
            w = ctx["world"]
            world_desc = f"世界: {w['name']}"
            if w.get("bg_color"):
                world_desc += f" 背景色={w['bg_color']}"
            if w.get("bg_strength"):
                world_desc += f" 强度={w['bg_strength']}"
            lines.append(f"\n{world_desc}")

        if ctx["active_object"]:
            lines.append(f"\n活动物体: {ctx['active_object']}")
        if ctx["selected_objects"]:
            lines.append(f"选中物体: {', '.join(ctx['selected_objects'])}")
        if ctx["camera"]:
            cam_desc = f"相机: {ctx['camera']['name']}"
            if ctx['camera'].get('lens'):
                cam_desc += f" 焦距={ctx['camera']['lens']}mm"
            lines.append(cam_desc)

        return "\n".join(lines)


# ------------------------------------------------------------
#  验证工具
# ------------------------------------------------------------

class BlenderVerifier:
    """验证场景状态是否符合预期"""

    @staticmethod
    def verify_object_exists(name: str) -> bool:
        return name in bpy.data.objects

    @staticmethod
    def verify_object_property(name: str, prop: str, expected, tolerance=0.05) -> dict:
        obj = bpy.data.objects.get(name)
        if not obj:
            return {"pass": False, "error": f"物体 '{name}' 不存在"}

        try:
            if prop in ("location", "scale", "rotation"):
                actual = list(getattr(obj, prop if prop != "rotation" else "rotation_euler"))
                if isinstance(expected, (list, tuple)) and len(expected) == 3:
                    match = all(abs(a - e) < tolerance for a, e in zip(actual, expected))
                    return {"pass": match, "actual": actual, "expected": expected}
            elif prop == "name":
                return {"pass": obj.name == expected, "actual": obj.name}
            elif prop == "type":
                return {"pass": obj.type == expected, "actual": obj.type}
            elif prop == "visible":
                actual = obj.visible_get()
                return {"pass": actual == expected, "actual": actual}
            elif prop == "animation_data":
                # 检查是否有动画数据
                has_anim = obj.animation_data is not None
                if expected in ("not_none", "exists", True, "true", "True"):
                    return {"pass": has_anim, "actual": "exists" if has_anim else "none"}
                elif expected in ("none", None, False, "false", "False"):
                    return {"pass": not has_anim, "actual": "exists" if has_anim else "none"}
                else:
                    return {"pass": has_anim, "actual": "exists" if has_anim else "none"}
            elif prop == "has_keyframes":
                # 检查是否有关键帧
                has_kf = (obj.animation_data is not None and
                          obj.animation_data.action is not None and
                          len(obj.animation_data.action.fcurves) > 0)
                if expected in (True, "true", "True", "yes"):
                    return {"pass": has_kf, "actual": has_kf}
                else:
                    return {"pass": not has_kf, "actual": has_kf}
            elif prop == "keyframe_count":
                # 检查关键帧数量
                kf_count = 0
                if obj.animation_data and obj.animation_data.action:
                    for fc in obj.animation_data.action.fcurves:
                        kf_count += len(fc.keyframe_points)
                if isinstance(expected, int):
                    return {"pass": kf_count >= expected, "actual": kf_count, "expected": f">={expected}"}
                return {"pass": kf_count > 0, "actual": kf_count}
            elif hasattr(obj, prop):
                actual = getattr(obj, prop)
                # 处理 not_none 类型的检查
                if expected in ("not_none", "exists"):
                    return {"pass": actual is not None, "actual": "exists" if actual else "none"}
                return {"pass": str(actual) == str(expected), "actual": str(actual)}
            else:
                return {"pass": False, "error": f"未知属性: {prop}"}
        except Exception as e:
            return {"pass": False, "error": str(e)}

    @staticmethod
    def verify_expectations(expectations: list) -> dict:
        """
        批量验证。expectations 格式:
        [
          {"type": "object_exists", "name": "Ball"},
          {"type": "object_not_exists", "name": "Cube"},
          {"type": "property", "name": "Ball", "prop": "location", "value": [0,0,0]},
          {"type": "object_count", "count": 3}
        ]
        """
        results = []
        all_pass = True

        for exp in expectations:
            t = exp.get("type", "")
            if t == "object_exists":
                ok = BlenderVerifier.verify_object_exists(exp["name"])
                results.append({"check": f"物体'{exp['name']}'存在", "pass": ok})
                if not ok:
                    all_pass = False

            elif t == "object_not_exists":
                ok = not BlenderVerifier.verify_object_exists(exp["name"])
                results.append({"check": f"物体'{exp['name']}'不存在", "pass": ok})
                if not ok:
                    all_pass = False

            elif t == "property":
                r = BlenderVerifier.verify_object_property(
                    exp["name"], exp["prop"], exp.get("value"))
                passed = r.get("pass", False)
                results.append({
                    "check": f"物体'{exp['name']}'.{exp['prop']} == {exp.get('value')}",
                    "pass": passed, "detail": r,
                })
                if not passed:
                    all_pass = False

            elif t == "object_count":
                actual = len(bpy.data.objects)
                ok = actual == exp.get("count", 0)
                results.append({
                    "check": f"物体数量=={exp.get('count')}", "pass": ok,
                    "actual": actual,
                })
                if not ok:
                    all_pass = False

        return {"all_pass": all_pass, "results": results}

    @staticmethod
    def format_report(verify_result: dict) -> str:
        lines = ["=== 验证报告 ==="]
        lines.append(f"结果: {'全部通过' if verify_result['all_pass'] else '存在失败项'}\n")
        for r in verify_result["results"]:
            icon = "PASS" if r["pass"] else "FAIL"
            lines.append(f"  [{icon}] {r['check']}")
            if not r["pass"] and "detail" in r:
                d = r["detail"]
                if "actual" in d:
                    lines.append(f"         实际值: {d['actual']}")
                if "error" in d:
                    lines.append(f"         错误: {d['error']}")
        return "\n".join(lines)


# ------------------------------------------------------------
#  MCP 工具注册表
# ------------------------------------------------------------

class BlenderMCP:
    """MCP 工具注册与调度 - 统一的工具调用接口"""

    TOOL_DEFINITIONS = [
        {
            "name": "get_scene_context",
            "description": "获取当前Blender场景的完整上下文信息(RAG)",
            "parameters": {},
        },
        {
            "name": "get_object_info",
            "description": "获取指定物体的详细信息（位置、尺寸、包围盒、材质、修改器等）",
            "parameters": {"name": "string - 物体名称"},
        },
        {
            "name": "execute_code",
            "description": "在Blender中执行Python代码（支持完整bpy/bmesh/mathutils API）",
            "parameters": {"code": "string - 要执行的Python代码"},
        },
        {
            "name": "verify_object_exists",
            "description": "验证指定名称的物体是否存在",
            "parameters": {"name": "string - 物体名称"},
        },
        {
            "name": "verify_expectations",
            "description": "批量验证场景状态是否符合预期",
            "parameters": {"expectations": "list - 验证条件列表"},
        },
    ]

    @classmethod
    def get_tool_definitions(cls) -> list:
        return cls.TOOL_DEFINITIONS

    @classmethod
    def get_tools_prompt(cls) -> str:
        """生成工具描述文本，嵌入到 system prompt 中供 LLM 了解可用能力"""
        lines = ["你可以使用以下 MCP 工具:"]
        for t in cls.TOOL_DEFINITIONS:
            params = ", ".join(f"{k}: {v}" for k, v in t["parameters"].items()) if t["parameters"] else "无"
            lines.append(f"  - {t['name']}: {t['description']} (参数: {params})")
        return "\n".join(lines)

    @classmethod
    def call_tool(cls, tool_name: str, params: dict = None):
        """统一工具调度入口"""
        params = params or {}
        if tool_name == "get_scene_context":
            return BlenderRAG.get_scene_context_text()
        elif tool_name == "get_object_info":
            return BlenderRAG.get_object_info_text(params.get("name", ""))
        elif tool_name == "execute_code":
            code = params.get("code", "")
            return MinimalCodeExecutor.execute(code)
        elif tool_name == "verify_object_exists":
            return BlenderVerifier.verify_object_exists(params.get("name", ""))
        elif tool_name == "verify_expectations":
            result = BlenderVerifier.verify_expectations(params.get("expectations", []))
            return BlenderVerifier.format_report(result)
        else:
            return f"[MCP] 未知工具: {tool_name}"
