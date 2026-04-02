# ------------------------------------------------------------
#  Local Cache - 磁盘持久化本地缓存
# ------------------------------------------------------------
#  对比 Claude Code 的缓存理念：
#
#  Claude Code 的缓存不是"缓存 LLM response"，而是：
#    1. memoize(getUserContext)  → 稳定 system prompt 前缀，对话级固定
#    2. Anthropic Prompt Cache   → API 服务端自动缓存 system prompt token
#    3. findRelevantMemories     → 按 query 从磁盘找相关记忆文件
#
#  Blender AI Agent 原缓存的问题：
#    - 把含场景状态的整个 response 做 MD5 缓存
#    - 场景每次不同 → 缓存键永不命中 → 缓存无效
#    - "相似度命中"返回旧场景的 response → 代码操作错误物体 → 危险
#
#  本模块的正确做法：
#    1. SystemPromptCache  → 只缓存与场景无关的稳定 prompt 部分
#    2. PlanCache          → 对相似目标复用"执行计划结构"（不复用代码）
#    3. SceneContextCache  → 同一 Blender 进程内短时缓存场景上下文（5s TTL）
#    4. 磁盘持久化         → Blender 重启后仍可命中 PlanCache
# ------------------------------------------------------------

import os
import json
import time
import hashlib
import threading
from datetime import datetime


# ------------------------------------------------------------
#  工具函数
# ------------------------------------------------------------

def _get_cache_dir() -> str:
    addon_dir = os.path.dirname(os.path.realpath(__file__))
    cache_dir = os.path.join(addon_dir, ".cache")
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    return cache_dir


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _extract_keywords(text: str) -> set:
    """提取关键词用于模糊匹配（中文双字 + 英文单词）"""
    import re
    text = text.lower()
    english = set(re.findall(r'[a-z]+', text))
    chinese_raw = re.findall(r'[\u4e00-\u9fff]+', text)
    chinese = set()
    for s in chinese_raw:
        chinese.add(s)
        for i in range(len(s) - 1):
            chinese.add(s[i:i+2])
    numbers = set(re.findall(r'\d+\.?\d*', text))
    return english | chinese | numbers


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ------------------------------------------------------------
#  1. SceneContextCache — Blender 进程内短时缓存（TTL=5s）
#     解决：同一步骤多次调用 get_scene_context 的重复扫描
# ------------------------------------------------------------

class SceneContextCache:
    """
    进程内短时缓存 Blender 场景上下文。
    TTL=5s：5秒内多次调用 get_scene_context 只扫描一次。
    用于 Agentic Loop 中同一 turn 内的重复查询。
    """
    _cache: dict = {}          # {key: {"text": str, "expires": float}}
    _lock = threading.Lock()
    TTL = 5.0                  # 秒

    @classmethod
    def get(cls, key: str = "default") -> str | None:
        with cls._lock:
            entry = cls._cache.get(key)
            if entry and time.time() < entry["expires"]:
                return entry["text"]
            return None

    @classmethod
    def set(cls, text: str, key: str = "default"):
        with cls._lock:
            cls._cache[key] = {
                "text": text,
                "expires": time.time() + cls.TTL,
            }

    @classmethod
    def invalidate(cls, key: str = "default"):
        """代码执行后主动失效，确保下次读到新状态"""
        with cls._lock:
            cls._cache.pop(key, None)

    @classmethod
    def invalidate_all(cls):
        with cls._lock:
            cls._cache.clear()


# ------------------------------------------------------------
#  2. PlanCache — 磁盘持久化执行计划缓存
#     解决：相似目标不用重新规划，复用结构化 steps
#     注意：只缓存"计划结构"，不缓存代码（代码要根据当前场景生成）
# ------------------------------------------------------------

class PlanCache:
    """
    对用户目标的执行计划做磁盘持久化缓存。

    缓存内容：
    - goal_keywords: 目标关键词集合
    - plan_steps: 步骤描述列表（含 description + code_hint，不含具体代码）
    - model_id: 生成该计划的模型
    - hits: 命中次数
    - created_at / last_hit: 时间戳

    命中条件：Jaccard 相似度 >= 0.75，且缓存未超过 7 天
    """

    CACHE_FILE = "plan_cache.json"
    SIMILARITY_THRESHOLD = 0.75
    TTL_DAYS = 7
    MAX_ENTRIES = 500
    _lock = threading.Lock()

    @classmethod
    def _get_path(cls) -> str:
        return os.path.join(_get_cache_dir(), cls.CACHE_FILE)

    @classmethod
    def _load(cls) -> dict:
        path = cls._get_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @classmethod
    def _save(cls, data: dict):
        try:
            with open(cls._get_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[PlanCache] 保存失败: {e}")

    @classmethod
    def find(cls, goal: str, model_id: str) -> dict | None:
        """查找相似目标的缓存计划，返回 plan dict 或 None"""
        with cls._lock:
            data = cls._load()
            if not data:
                return None

            goal_kw = _extract_keywords(goal)
            now = time.time()
            ttl_sec = cls.TTL_DAYS * 86400
            best = None
            best_sim = 0.0

            for key, entry in data.items():
                # 跳过过期
                if now - entry.get("created_at", 0) > ttl_sec:
                    continue
                # 模型须匹配
                if entry.get("model_id") != model_id:
                    continue

                cached_kw = set(entry.get("goal_keywords", []))
                sim = _jaccard(goal_kw, cached_kw)
                if sim >= cls.SIMILARITY_THRESHOLD and sim > best_sim:
                    best_sim = sim
                    best = (key, entry, sim)

            if best:
                key, entry, sim = best
                # 更新命中统计
                entry["hits"] = entry.get("hits", 0) + 1
                entry["last_hit"] = now
                data[key] = entry
                cls._save(data)
                print(f"[PlanCache] 命中 (相似度 {sim:.0%})，复用计划: {entry.get('goal', '')[:40]}")
                return {
                    "steps": entry["plan_steps"],
                    "analysis": entry.get("analysis", goal),
                    "verification": entry.get("verification", []),
                    "_cache_hit": True,
                    "_similarity": sim,
                }
            return None

    @classmethod
    def save(cls, goal: str, model_id: str, plan: dict):
        """保存执行计划到磁盘缓存"""
        steps = plan.get("steps", [])
        if not steps:
            return

        # 过滤掉计划步骤中的具体代码（代码需根据实时场景生成）
        clean_steps = []
        for s in steps:
            clean_steps.append({
                "id": s.get("id"),
                "description": s.get("description", ""),
                "code_hint": s.get("code_hint", ""),
            })

        with cls._lock:
            data = cls._load()

            # LRU：超过上限时清理最旧的
            if len(data) >= cls.MAX_ENTRIES:
                sorted_keys = sorted(data.keys(), key=lambda k: data[k].get("last_hit", data[k].get("created_at", 0)))
                for old_key in sorted_keys[:50]:
                    del data[old_key]

            key = _md5(f"{model_id}:{goal}")
            data[key] = {
                "goal": goal,
                "goal_keywords": list(_extract_keywords(goal)),
                "model_id": model_id,
                "plan_steps": clean_steps,
                "analysis": plan.get("analysis", goal),
                "verification": plan.get("verification", []),
                "created_at": time.time(),
                "last_hit": time.time(),
                "hits": 0,
            }
            cls._save(data)
            print(f"[PlanCache] 已保存计划: {goal[:40]} ({len(clean_steps)} 步)")

    @classmethod
    def get_stats(cls) -> dict:
        """获取缓存统计"""
        with cls._lock:
            data = cls._load()
            now = time.time()
            ttl_sec = cls.TTL_DAYS * 86400
            total = len(data)
            valid = sum(1 for e in data.values() if now - e.get("created_at", 0) <= ttl_sec)
            total_hits = sum(e.get("hits", 0) for e in data.values())
            try:
                size_kb = os.path.getsize(cls._get_path()) / 1024
            except Exception:
                size_kb = 0
            return {
                "total": total,
                "valid": valid,
                "expired": total - valid,
                "total_hits": total_hits,
                "size_kb": round(size_kb, 1),
            }

    @classmethod
    def clear(cls):
        """清除所有缓存"""
        with cls._lock:
            path = cls._get_path()
            if os.path.exists(path):
                os.remove(path)

    @classmethod
    def clear_expired(cls):
        """清除过期条目"""
        with cls._lock:
            data = cls._load()
            now = time.time()
            ttl_sec = cls.TTL_DAYS * 86400
            before = len(data)
            data = {k: v for k, v in data.items()
                    if now - v.get("created_at", 0) <= ttl_sec}
            cls._save(data)
            return before - len(data)


# ------------------------------------------------------------
#  3. SystemPromptCache — 稳定 system prompt 部分的内存缓存
#     解决：每次调用都重复生成相同的 EXEC_SYSTEM_PROMPT / PLAN_SYSTEM_PROMPT
#     对应 Claude Code 的 memoize(getUserContext)
# ------------------------------------------------------------

class SystemPromptCache:
    """
    对话级 system prompt 缓存（纯内存，进程生命周期内有效）。
    缓存的是与场景无关的稳定 prompt（如 EXEC_SYSTEM_PROMPT、PLAN_SYSTEM_PROMPT）。
    当 mcp_tools 描述变化时自动失效。
    """
    _cache: dict = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, key: str) -> str | None:
        with cls._lock:
            return cls._cache.get(key)

    @classmethod
    def set(cls, key: str, prompt: str):
        with cls._lock:
            cls._cache[key] = prompt

    @classmethod
    def invalidate_all(cls):
        with cls._lock:
            cls._cache.clear()


# ------------------------------------------------------------
#  4. ResponseCache — 精确响应缓存（仅用于完全相同的请求）
#     仅缓存"系统提示 + 用户输入"完全一致的请求
#     不做相似度匹配（相似度匹配只用于 PlanCache 的计划结构，不用于 response）
# ------------------------------------------------------------

class ResponseCache:
    """
    精确匹配的 LLM response 磁盘缓存。

    适用场景：
    - PLAN 阶段：相同目标 + 相同场景摘要（稳定的规划输入）
    - 不适用：执行代码生成（每次场景不同）

    缓存键：MD5(model_id + system_prompt_hash + user_prompt_hash)
    TTL：24小时（规划结果超过一天视为过期）
    """

    CACHE_FILE = "response_cache.json"
    TTL_HOURS = 24
    MAX_ENTRIES = 200
    _lock = threading.Lock()

    @classmethod
    def _get_path(cls) -> str:
        return os.path.join(_get_cache_dir(), cls.CACHE_FILE)

    @classmethod
    def _load(cls) -> dict:
        path = cls._get_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @classmethod
    def _save(cls, data: dict):
        try:
            with open(cls._get_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            print(f"[ResponseCache] 保存失败: {e}")

    @classmethod
    def make_key(cls, model_id: str, system_prompt: str, user_prompt: str) -> str:
        content = f"{model_id}|{_md5(system_prompt)}|{_md5(user_prompt)}"
        return _md5(content)

    @classmethod
    def get(cls, key: str) -> str | None:
        with cls._lock:
            data = cls._load()
            entry = data.get(key)
            if not entry:
                return None
            # 检查 TTL
            if time.time() - entry.get("created_at", 0) > cls.TTL_HOURS * 3600:
                return None
            entry["hits"] = entry.get("hits", 0) + 1
            entry["last_hit"] = time.time()
            data[key] = entry
            cls._save(data)
            print(f"[ResponseCache] 命中，节省 {entry.get('total_tokens', 0)} tokens")
            return entry["response"]

    @classmethod
    def set(cls, key: str, response: str, total_tokens: int = 0):
        with cls._lock:
            data = cls._load()
            if len(data) >= cls.MAX_ENTRIES:
                # 淘汰最旧的
                sorted_keys = sorted(data.keys(), key=lambda k: data[k].get("last_hit", data[k].get("created_at", 0)))
                for old_key in sorted_keys[:30]:
                    del data[old_key]
            data[key] = {
                "response": response,
                "total_tokens": total_tokens,
                "created_at": time.time(),
                "last_hit": time.time(),
                "hits": 0,
            }
            cls._save(data)

    @classmethod
    def get_stats(cls) -> dict:
        with cls._lock:
            data = cls._load()
            now = time.time()
            ttl_sec = cls.TTL_HOURS * 3600
            valid = sum(1 for e in data.values() if now - e.get("created_at", 0) <= ttl_sec)
            total_hits = sum(e.get("hits", 0) for e in data.values())
            saved_tokens = sum(e.get("total_tokens", 0) * e.get("hits", 0) for e in data.values())
            try:
                size_kb = os.path.getsize(cls._get_path()) / 1024
            except Exception:
                size_kb = 0
            return {
                "total": len(data),
                "valid": valid,
                "total_hits": total_hits,
                "saved_tokens": saved_tokens,
                "size_kb": round(size_kb, 1),
            }

    @classmethod
    def clear(cls):
        with cls._lock:
            path = cls._get_path()
            if os.path.exists(path):
                os.remove(path)

    @classmethod
    def clear_expired(cls):
        with cls._lock:
            data = cls._load()
            now = time.time()
            ttl_sec = cls.TTL_HOURS * 3600
            before = len(data)
            data = {k: v for k, v in data.items()
                    if now - v.get("created_at", 0) <= ttl_sec}
            cls._save(data)
            return before - len(data)


# ------------------------------------------------------------
#  统一接口
# ------------------------------------------------------------

def get_all_stats() -> dict:
    """获取所有缓存的统计信息"""
    plan = PlanCache.get_stats()
    resp = ResponseCache.get_stats()
    return {
        "plan_cache": plan,
        "response_cache": resp,
        "total_size_kb": plan["size_kb"] + resp["size_kb"],
        "total_hits": plan["total_hits"] + resp["total_hits"],
        "saved_tokens": resp["saved_tokens"],
    }


def clear_all_caches():
    """清除所有磁盘缓存"""
    PlanCache.clear()
    ResponseCache.clear()
    SceneContextCache.invalidate_all()
    SystemPromptCache.invalidate_all()
    print("[Cache] 所有缓存已清除")


def clear_expired():
    """清除过期条目"""
    p = PlanCache.clear_expired()
    r = ResponseCache.clear_expired()
    print(f"[Cache] 清除过期: PlanCache -{p}, ResponseCache -{r}")
    return p + r
