import sqlite3
import json
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import datetime

from utils.logger import get_logger
logger = get_logger(__name__)

@dataclass
class ConversationContext:
    """Контекст разговора"""
    user_id: str
    conversation_history: List[Dict]
    user_preferences: Dict
    context_window: int = 10
    created_at: str = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)

class MemoryManager:
    """Менеджер памяти для хранения контекста"""
    
    def __init__(self, db_path: str = "conversation_memory.db"):
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        """Инициализация базы данных"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                user_id TEXT PRIMARY KEY,
                history TEXT,
                preferences TEXT,
                created_at TEXT,
                updated_at TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT,
                content TEXT,
                metadata TEXT,
                created_at TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"База данных инициализирована: {self.db_path}")
    
    def _get_connection(self):
        """Получение соединения с БД"""
        return sqlite3.connect(self.db_path)
    
    def save_conversation(self, user_id: str, history: List[Dict], preferences: Dict):
        """Сохранение истории разговора"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO conversations 
            (user_id, history, preferences, updated_at)
            VALUES (?, ?, ?, ?)
        ''', (
            user_id,
            json.dumps(history, ensure_ascii=False),
            json.dumps(preferences, ensure_ascii=False),
            datetime.datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        logger.debug(f"Сохранен разговор для пользователя: {user_id}")
    
    def load_conversation(self, user_id: str) -> Optional[ConversationContext]:
        """Загрузка истории разговора"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute(
            'SELECT history, preferences, created_at FROM conversations WHERE user_id = ?',
            (user_id,)
        )
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            history = json.loads(result[0])
            preferences = json.loads(result[1])
            return ConversationContext(
                user_id=user_id,
                conversation_history=history,
                user_preferences=preferences,
                created_at=result[2]
            )
        return None
    
    def add_to_knowledge_base(self, topic: str, content: str, metadata: Dict = None):
        """Добавление в базу знаний"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO knowledge_base (topic, content, metadata, created_at)
            VALUES (?, ?, ?, ?)
        ''', (
            topic,
            content,
            json.dumps(metadata or {}, ensure_ascii=False),
            datetime.datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        logger.debug(f"Добавлено в базу знаний: {topic}")
    
    def search_knowledge_base(self, query: str, limit: int = 5) -> List[Dict]:
        """Поиск в базе знаний"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT topic, content, metadata FROM knowledge_base 
            WHERE topic LIKE ? OR content LIKE ?
            LIMIT ?
        ''', (f'%{query}%', f'%{query}%', limit))
        
        results = []
        for row in cursor.fetchall():
            results.append({
                'topic': row[0],
                'content': row[1],
                'metadata': json.loads(row[2])
            })
        
        conn.close()
        return results
    
    def get_user_ids(self) -> List[str]:
        """Получение списка пользователей"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT user_id FROM conversations')
        user_ids = [row[0] for row in cursor.fetchall()]
        
        conn.close()
        return user_ids