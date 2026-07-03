from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class Session:
    """会话仅承载消息时间线，不与某个 agent 绑定。"""
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[dict[str, str]] = field(default_factory=list)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, title: str | None = None) -> Session:
        sid = str(uuid.uuid4())
        now = _utc_iso()
        sess = Session(
            id=sid,
            title=title or "新会话",
            created_at=now,
            updated_at=now,
            messages=[],
        )
        with self._lock:
            self._sessions[sid] = sess
        return sess

    def list_summaries(self) -> list[dict[str, str | int]]:
        with self._lock:
            rows = list(self._sessions.values())
        rows.sort(key=lambda s: s.updated_at, reverse=True)
        return [
            {
                "id": s.id,
                "title": s.title,
                "updated_at": s.updated_at,
                "message_count": len(s.messages),
            }
            for s in rows
        ]

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            s = self._sessions.get(session_id)
            if not s:
                return None
            return Session(
                id=s.id,
                title=s.title,
                created_at=s.created_at,
                updated_at=s.updated_at,
                messages=[dict(m) for m in s.messages],
            )

    def delete(self, session_id: str) -> bool:
        with self._lock:
            if session_id not in self._sessions:
                return False
            del self._sessions[session_id]
            return True

    def append_round(
        self,
        session_id: str,
        user_content: str,
        assistant_turns: list[tuple[str, str, str]],
        image_results: list[dict] | None = None,
        images: list[str] | None = None,
    ) -> None:
        """写入一轮：一条 user，随后多条 assistant（agent_id, agent_name, content），可选图片。"""
        with self._lock:
            s = self._sessions.get(session_id)
            if not s:
                return
            user_msg: dict[str, Any] = {"role": "user", "content": user_content}
            if images:
                user_msg["images"] = images
            s.messages.append(user_msg)
            if s.title in ("新会话", "") or not s.title.strip():
                s.title = (user_content.strip()[:40] + ("…" if len(user_content.strip()) > 40 else "")) or "新会话"
            for aid, aname, text in assistant_turns:
                s.messages.append(
                    {
                        "role": "assistant",
                        "agent_id": aid,
                        "agent_name": aname,
                        "content": text,
                    }
                )
            if image_results:
                for img in image_results:
                    s.messages.append({
                        "role": "image",
                        "content": img.get("prompt", ""),
                        "image_url": img.get("image_url", ""),
                        "generation_id": img.get("generation_id", ""),
                    })
            s.updated_at = _utc_iso()


sessions_store = SessionStore()
