# ------------------------------------------------------------
#  Session Manager - 会话管理
# ------------------------------------------------------------
#  管理多个对话会话，每个会话有独立的状态、日志、token统计
# ------------------------------------------------------------

import json
import os
from datetime import datetime


def get_sessions_dir():
    """获取会话存储目录"""
    addon_dir = os.path.dirname(os.path.realpath(__file__))
    sessions_dir = os.path.join(addon_dir, "sessions")
    if not os.path.exists(sessions_dir):
        os.makedirs(sessions_dir)
    return sessions_dir


class Session:
    """单个会话"""

    def __init__(self, session_id: str = None, name: str = "新会话"):
        self.id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.name = name
        self.created = datetime.now().isoformat()
        self.updated = self.created
        self.goal = ""
        self.logs = []
        self.plan = None
        self.phase = "idle"
        self.success = None
        self.token_stats = {
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "total_requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }
        self.cache = {}  # 会话级缓存

    def to_dict(self) -> dict:
        # 将 cache 中的 keywords (set) 转为 list 以便 JSON 序列化
        serializable_cache = {}
        for key, entry in self.cache.items():
            entry_copy = entry.copy()
            if "keywords" in entry_copy and isinstance(entry_copy["keywords"], set):
                entry_copy["keywords"] = list(entry_copy["keywords"])
            serializable_cache[key] = entry_copy

        return {
            "id": self.id,
            "name": self.name,
            "created": self.created,
            "updated": self.updated,
            "goal": self.goal,
            "logs": self.logs,
            "plan": self.plan,
            "phase": self.phase,
            "success": self.success,
            "token_stats": self.token_stats,
            "cache": serializable_cache,  # 现在保存缓存
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        session = cls(session_id=data.get("id"), name=data.get("name", "未命名"))
        session.created = data.get("created", session.created)
        session.updated = data.get("updated", session.updated)
        session.goal = data.get("goal", "")
        session.logs = data.get("logs", [])
        session.plan = data.get("plan")
        session.phase = data.get("phase", "idle")
        session.success = data.get("success")
        session.token_stats = data.get("token_stats", session.token_stats)

        # 恢复缓存，将 keywords list 转回 set
        raw_cache = data.get("cache", {})
        for key, entry in raw_cache.items():
            if "keywords" in entry and isinstance(entry["keywords"], list):
                entry["keywords"] = set(entry["keywords"])
        session.cache = raw_cache

        return session

    def save(self):
        """保存会话到文件"""
        self.updated = datetime.now().isoformat()
        filepath = os.path.join(get_sessions_dir(), f"{self.id}.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def clear_logs(self):
        """清除日志但保留统计"""
        self.logs = []
        self.plan = None
        self.phase = "idle"
        self.success = None


class SessionManager:
    """会话管理器"""

    _current_session: Session = None
    _sessions_list: list = None  # 缓存会话列表

    @classmethod
    def get_current(cls) -> Session:
        """获取当前会话"""
        if cls._current_session is None:
            # 尝试加载最近的会话，或创建新会话
            sessions = cls.list_sessions()
            if sessions:
                cls._current_session = cls.load_session(sessions[0]["id"])
            else:
                cls._current_session = Session(name="默认会话")
                cls._current_session.save()
        return cls._current_session

    @classmethod
    def new_session(cls, name: str = None) -> Session:
        """创建新会话"""
        name = name or f"会话 {datetime.now().strftime('%m-%d %H:%M')}"
        session = Session(name=name)
        session.save()
        cls._current_session = session
        cls._sessions_list = None  # 清除缓存
        return session

    @classmethod
    def switch_session(cls, session_id: str) -> Session:
        """切换到指定会话"""
        session = cls.load_session(session_id)
        if session:
            cls._current_session = session
        return cls._current_session

    @classmethod
    def load_session(cls, session_id: str) -> Session:
        """加载会话"""
        filepath = os.path.join(get_sessions_dir(), f"{session_id}.json")
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return Session.from_dict(data)
            except Exception as e:
                print(f"[Session] 加载失败: {e}")
        return None

    @classmethod
    def delete_session(cls, session_id: str) -> bool:
        """删除会话"""
        filepath = os.path.join(get_sessions_dir(), f"{session_id}.json")
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
                cls._sessions_list = None  # 清除缓存
                # 如果删除的是当前会话，切换到其他会话
                if cls._current_session and cls._current_session.id == session_id:
                    sessions = cls.list_sessions()
                    if sessions:
                        cls._current_session = cls.load_session(sessions[0]["id"])
                    else:
                        cls._current_session = None
                return True
        except Exception as e:
            print(f"[Session] 删除失败: {e}")
        return False

    @classmethod
    def list_sessions(cls) -> list:
        """列出所有会话（按更新时间倒序）"""
        if cls._sessions_list is not None:
            return cls._sessions_list

        sessions_dir = get_sessions_dir()
        sessions = []

        if not os.path.exists(sessions_dir):
            return sessions

        for filename in os.listdir(sessions_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(sessions_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        sessions.append({
                            "id": data.get("id", filename[:-5]),
                            "name": data.get("name", "未命名"),
                            "goal": data.get("goal", "")[:30],
                            "updated": data.get("updated", ""),
                            "phase": data.get("phase", "idle"),
                            "total_tokens": data.get("token_stats", {}).get("total_tokens", 0),
                        })
                except Exception:
                    pass

        # 按更新时间倒序
        sessions.sort(key=lambda x: x.get("updated", ""), reverse=True)
        cls._sessions_list = sessions
        return sessions

    @classmethod
    def rename_session(cls, session_id: str, new_name: str) -> bool:
        """重命名会话"""
        session = cls.load_session(session_id)
        if session:
            session.name = new_name
            session.save()
            cls._sessions_list = None  # 清除缓存
            if cls._current_session and cls._current_session.id == session_id:
                cls._current_session.name = new_name
            return True
        return False

    @classmethod
    def save_current(cls):
        """保存当前会话"""
        if cls._current_session:
            cls._current_session.save()
            cls._sessions_list = None  # 清除缓存

    @classmethod
    def clear_cache(cls):
        """清除会话列表缓存"""
        cls._sessions_list = None
