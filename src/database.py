import hashlib
import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

DB_PATH = os.path.join("data", "assistant.db")


def _get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """Sohbet geçmişi ve yanıt önbelleği tablolarını oluşturur."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                attachments_json TEXT,
                extraction_json TEXT,
                verification_json TEXT,
                provider TEXT,
                timestamp TEXT,
                from_cache INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
            """
        )
        try:
            conn.execute("ALTER TABLE messages ADD COLUMN verification_json TEXT")
        except sqlite3.OperationalError:
            pass

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                mode TEXT NOT NULL,
                response_text TEXT NOT NULL,
                is_json INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )


def ensure_session(session_id: str, title: str, mode: str) -> None:
    """Oturum yoksa oluşturur, varsa güncellenme zamanını yeniler."""
    now = datetime.now().isoformat(timespec="seconds")
    clean_title = (title[:32] + "...") if len(title) > 32 else title
    with _get_connection() as conn:
        existing = conn.execute(
            "SELECT id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO sessions (id, title, mode, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, clean_title, mode, now, now),
            )
        else:
            conn.execute(
                "UPDATE sessions SET updated_at = ?, mode = ? WHERE id = ?",
                (now, mode, session_id),
            )


def list_sessions(limit: int = 12) -> list[dict]:
    """Son sohbet oturumlarını yeniden eskiye sıralar."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, title, mode, updated_at
            FROM sessions
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_session(session_id: str) -> None:
    """Seçilen oturumu ve ona bağlı tüm mesajları siler."""
    with _get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))


def save_message(
    session_id: str,
    role: str,
    content: str,
    attachments: Optional[list[str]] = None,
    extraction: Optional[dict] = None,
    verification: Optional[dict] = None,
    provider: str = "",
    timestamp: str = "",
    from_cache: bool = False,
) -> None:
    """Tek bir mesajı SQLite veritabanına kaydeder."""
    now = datetime.now().isoformat(timespec="seconds")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages (
                session_id, role, content, attachments_json,
                extraction_json, verification_json, provider, timestamp, from_cache, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                json.dumps(attachments, ensure_ascii=False) if attachments else None,
                json.dumps(extraction, ensure_ascii=False) if extraction else None,
                json.dumps(verification, ensure_ascii=False) if verification else None,
                provider,
                timestamp,
                1 if from_cache else 0,
                now,
            ),
        )
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (now, session_id),
        )


def get_session_messages(session_id: str) -> list[dict]:
    """Bir oturuma ait tüm mesajları sırayla getirir."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content, attachments_json, extraction_json, verification_json,
                   provider, timestamp, from_cache
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    messages = []
    for row in rows:
        messages.append(
            {
                "role": row["role"],
                "content": row["content"],
                "attachments": json.loads(row["attachments_json"])
                if row["attachments_json"]
                else [],
                "extraction": json.loads(row["extraction_json"])
                if row["extraction_json"]
                else None,
                "verification": json.loads(row["verification_json"])
                if row["verification_json"]
                else None,
                "provider": row["provider"] or "",
                "timestamp": row["timestamp"] or "",
                "from_cache": bool(row["from_cache"]),
            }
        )
    return messages


def build_history_context(messages: list[dict], max_messages: int = 6) -> str:
    """Modelin önceki konuşmayı hatırlaması için son mesajları metne çevirir."""
    recent = messages[-max_messages:]
    if not recent:
        return ""
    lines = ["ÖNCEKİ SOHBET GEÇMİŞİ (bağlam için kullan, görselde olmayan bilgi uydurma):"]
    for msg in recent:
        speaker = "Kullanıcı" if msg["role"] == "user" else "Asistan"
        text = msg["content"].strip().replace("\n", " ")
        if len(text) > 350:
            text = text[:350] + "..."
        lines.append(f"- {speaker}: {text}")
    return "\n".join(lines)


def compute_cache_key(
    provider: str,
    mode: str,
    prompt: str,
    images: list,
    history_context: str = "",
) -> str:
    """Sağlayıcı, mod, soru, geçmiş ve görsellerden benzersiz SHA-256 anahtarı üretir."""
    hasher = hashlib.sha256()
    hasher.update(provider.lower().encode("utf-8"))
    hasher.update(b"|")
    hasher.update(mode.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(prompt.strip().lower().encode("utf-8"))
    hasher.update(b"|")
    hasher.update(history_context.encode("utf-8"))
    for img in images:
        hasher.update(b"|")
        hasher.update(f"{img.size}-{img.mode}".encode("utf-8"))
        hasher.update(img.tobytes())
    return hasher.hexdigest()


def get_cached_response(cache_key: str) -> Optional[dict]:
    """Önbellekte eşleşen yanıt varsa döndürür."""
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT response_text, is_json, created_at
            FROM response_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        return dict(row) if row else None


def set_cached_response(
    cache_key: str,
    provider: str,
    mode: str,
    response_text: str,
    is_json: bool = False,
) -> None:
    """Model yanıtını kota koruması için önbelleğe kaydeder."""
    now = datetime.now().isoformat(timespec="seconds")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO response_cache (
                cache_key, provider, mode, response_text, is_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (cache_key, provider, mode, response_text, 1 if is_json else 0, now),
        )


def clear_cache() -> None:
    """Tüm önbellek kayıtlarını temizler."""
    with _get_connection() as conn:
        conn.execute("DELETE FROM response_cache")

def get_analytics_summary() -> dict:
    """Raporlar sekmesi için SQLite veritabanından canlı özet metrikler çıkarır."""
    with _get_connection() as conn:
        total_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        total_cache = conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]

        assistant_rows = conn.execute(
            "SELECT from_cache, verification_json FROM messages WHERE role = 'assistant'"
        ).fetchall()

        mode_rows = conn.execute(
            """
            SELECT mode, COUNT(*) AS adet
            FROM sessions
            GROUP BY mode
            ORDER BY adet DESC
            """
        ).fetchall()

    total_answers = len(assistant_rows)
    cached_hits = sum(1 for r in assistant_rows if r["from_cache"])

    verified_count = 0
    warning_count = 0
    for r in assistant_rows:
        if r["verification_json"]:
            try:
                v = json.loads(r["verification_json"])
                if v.get("status") == "verified":
                    verified_count += 1
                elif v.get("status") == "warning":
                    warning_count += 1
            except Exception:
                pass

    ocr_total = verified_count + warning_count
    cache_rate = round((cached_hits / total_answers) * 100) if total_answers else 0
    ocr_rate = round((verified_count / ocr_total) * 100) if ocr_total else 0

    return {
        "total_sessions": total_sessions,
        "total_answers": total_answers,
        "cached_hits": cached_hits,
        "cache_entries": total_cache,
        "cache_rate": cache_rate,
        "ocr_verified": verified_count,
        "ocr_warnings": warning_count,
        "ocr_rate": ocr_rate,
        "mode_breakdown": [dict(r) for r in mode_rows],
    }