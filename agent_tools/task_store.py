"""Local, single-user SQLite task repository. No model or UI dependencies."""
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


DEFAULT_DB = Path.home() / '.enterprise-rag-agent' / 'tasks.sqlite3'


class TaskStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL CHECK(length(trim(title)) BETWEEN 1 AND 160),
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'in_progress', 'done')),
                priority TEXT NOT NULL DEFAULT 'normal'
                    CHECK(priority IN ('low', 'normal', 'high')),
                version INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )''')

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def create(self, title: str, priority: str = 'normal') -> dict:
        with self._connection() as conn:
            cursor = conn.execute('INSERT INTO tasks(title, priority) VALUES (?, ?)',
                                  (title, priority))
            return dict(conn.execute('SELECT * FROM tasks WHERE id = ?',
                                     (cursor.lastrowid,)).fetchone())

    def get(self, task_id: int) -> dict | None:
        with self._connection() as conn:
            row = conn.execute('SELECT * FROM tasks WHERE id = ?', (task_id,)).fetchone()
            return dict(row) if row is not None else None

    def find_by_title(self, title: str) -> list[dict]:
        """Exact title matching (Unicode casefold), at most two matches.

        Two matches are sufficient to detect ambiguity. No fuzzy selection.
        """
        with self._connection() as conn:
            conn.create_function('casefold', 1, str.casefold, deterministic=True)
            rows = conn.execute(
                'SELECT * FROM tasks WHERE casefold(title) = ? ORDER BY id LIMIT 2',
                (title.strip().casefold(),)
            ).fetchall()
            return [dict(row) for row in rows]

    def list(self, status: str | None = None, limit: int = 10,
             after_id: int = 0) -> dict:
        if not 1 <= limit <= 20 or after_id < 0:
            raise ValueError('Invalid pagination.')
        with self._connection() as conn:
            rows = conn.execute('''SELECT * FROM tasks WHERE id > ?
                AND (? IS NULL OR status = ?) ORDER BY id LIMIT ?''',
                (after_id, status, status, limit + 1)).fetchall()
        tasks = [dict(row) for row in rows[:limit]]
        return {'tasks': tasks, 'has_more': len(rows) > limit,
                'next_after_id': tasks[-1]['id'] if len(rows) > limit else None}

    def update(self, task_id: int, version: int, status: str | None = None,
               priority: str | None = None) -> dict | None:
        if status is None and priority is None:
            raise ValueError('No changes supplied.')
        with self._connection() as conn:
            cursor = conn.execute('''UPDATE tasks SET status = COALESCE(?, status),
                priority = COALESCE(?, priority), version = version + 1,
                updated_at = CURRENT_TIMESTAMP WHERE id = ? AND version = ?''',
                (status, priority, task_id, version))
            if cursor.rowcount != 1:
                return None
            return dict(conn.execute('SELECT * FROM tasks WHERE id = ?',
                                     (task_id,)).fetchone())

    def delete(self, task_id: int, version: int) -> bool:
        with self._connection() as conn:
            cursor = conn.execute('DELETE FROM tasks WHERE id = ? AND version = ?',
                                  (task_id, version))
            return cursor.rowcount == 1
