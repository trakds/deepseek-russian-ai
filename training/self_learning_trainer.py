import torch
import torch.nn as nn
from typing import List, Dict, Optional
import os
from datetime import datetime

# Исправлены импорты - относительные пути
from core.config import TrainingConfig
from features.self_learning import SelfLearningManager, LearningStrategy, ThoughtProcess
from utils.logger import get_logger

logger = get_logger(__name__)

class SelfLearningTrainer:
    """Тренер с поддержкой самообучения и мета-мышления"""
    
    def __init__(self, base_trainer, config: TrainingConfig):
        self.base_trainer = base_trainer
        self.config = config
        self.model = base_trainer.model
        self.tokenizer = base_trainer.tokenizer
        
        # Инициализация менеджера самообучения
        self.self_learning_manager = SelfLearningManager(self.model, self.tokenizer)
        
        # Состояние самообучения
        self.self_learning_enabled = True
        self.meta_learning_interval = 100  # Эпизодов между мета-обучением
        self.episode_count = 0
        
        logger.info("SelfLearningTrainer инициализирован")

    def train_with_self_learning(self, train_texts: List[str], val_texts: Optional[List[str]] = None) -> Dict:
        """Обучение с поддержкой самообучения"""
        logger.info("Запуск обучения с самообучением...")
        
        # Стандартное обучение
        base_result = self.base_trainer.train(train_texts, val_texts)
        
        # Дополнительное самообучение на проблемных областях
        if self.self_learning_enabled:
            self_learning_result = self._conduct_self_learning_session(train_texts)
            base_result['self_learning'] = self_learning_result
        
        return base_result

    def _conduct_self_learning_session(self, texts: List[str]) -> Dict:
        """Проведение сессии самообучения"""
        logger.info("Проведение сессии самообучения...")
        
        # Анализ проблемных областей
        problem_areas = self._identify_problem_areas(texts)
        
        # Активное обучение по проблемным областям
        learning_results = []
        for area in problem_areas[:3]:  # Ограничение 3 областями
            result = self.self_learning_manager.active_learning_session(
                topics=[area],
                duration_minutes=15
            )
            learning_results.append(result)
        
        # Оптимизация стратегий мышления
        optimization_result = self.self_learning_manager.optimize_thinking_strategies()
        
        return {
            "problem_areas_targeted": problem_areas[:3],
            "learning_sessions": learning_results,
            "strategy_optimization": optimization_result,
            "total_self_learning_time": sum(result.get('session_duration_minutes', 0) for result in learning_results)
        }

    def _identify_problem_areas(self, texts: List[str]) -> List[str]:
        """Идентификация проблемных областей на основе текстов"""
        from collections import Counter
        import re
        
        # Анализ тем в текстах
        all_topics = []
        for text in texts:
            topics = self.self_learning_manager._extract_topics(text)
            all_topics.extend(topics)
        
        # Поиск тем с низкой уверенностью
        problem_areas = []
        topic_counter = Counter(all_topics)
        
        for topic, count in topic_counter.most_common(10):
            progress = self.self_learning_manager.meta_learning_state.learning_progress.get(topic, 0)
            if progress < 0.6 and count >= 3:  # Низкая уверенность и достаточная частота
                problem_areas.append(topic)
        
        return problem_areas

    def generate_with_metacognition(self, prompt: str, user_id: str = "default", **kwargs) -> Dict:
        """Генерация с мета-познанием и саморефлексией"""
        context = self._get_user_context(user_id)
        
        # Обработка с мета-мышлением
        result = self.self_learning_manager.process_with_metacognition(prompt, context)
        
        # Обновление счетчика эпизодов
        self.episode_count += 1
        
        # Периодическое мета-обучение
        if self.episode_count % self.meta_learning_interval == 0:
            self._conduct_meta_learning()
        
        return result

    def _get_user_context(self, user_id: str) -> Dict:
        """Получение контекста пользователя"""
        try:
            from ..features.memory_manager import MemoryManager
            memory_manager = MemoryManager()
            context = memory_manager.load_conversation(user_id)
            
            if context:
                return {
                    'user_preferences': context.user_preferences,
                    'recent_conversation': context.conversation_history[-3:] if context.conversation_history else [],
                    'conversation_style': self._analyze_conversation_style(context.conversation_history)
                }
        except Exception as e:
            logger.error(f"Ошибка получения контекста пользователя: {e}")
        
        return {}

    def _analyze_conversation_style(self, history: List[Dict]) -> str:
        """Анализ стиля общения пользователя"""
        if not history:
            return "neutral"
        
        # Простой анализ на основе последних сообщений
        recent_text = " ".join([msg.get('user', '') for msg in history[-5:]])
        recent_text_lower = recent_text.lower()
        
        if any(word in recent_text_lower for word in ['спасибо', 'пожалуйста', 'благодарю']):
            return "polite"
        elif any(word in recent_text_lower for word in ['срочно', 'быстрее', 'немедленно']):
            return "urgent"
        elif any(word in recent_text_lower for word in ['подробно', 'объясни', 'расскажи']):
            return "detailed"
        
        return "neutral"

    def _conduct_meta_learning(self):
        """Проведение сессии мета-обучения"""
        logger.info("Проведение сессии мета-обучения...")
        
        # Анализ эффективности текущих стратегий
        analytics = self.self_learning_manager.get_learning_analytics()
        
        # Оптимизация стратегий
        optimization_result = self.self_learning_manager.optimize_thinking_strategies()
        
        # Активное обучение на пробелах
        if analytics.get('knowledge_gaps'):
            self.self_learning_manager.active_learning_session(
                topics=analytics['knowledge_gaps'][:2],
                duration_minutes=10
            )
        
        logger.info(f"Мета-обучение завершено. Оптимизированные стратегии: {optimization_result.get('optimized_strategies', [])}")

    def get_learning_analytics(self) -> Dict:
        """Получение аналитики обучения"""
        return self.self_learning_manager.get_learning_analytics()

    def enable_self_learning(self, enabled: bool = True):
        """Включение/выключение самообучения"""
        self.self_learning_enabled = enabled
        status = "включено" if enabled else "выключено"
        logger.info(f"Самообучение {status}")

    def set_meta_learning_interval(self, interval: int):
        """Установка интервала мета-обучения"""
        self.meta_learning_interval = interval
        logger.info(f"Интервал мета-обучения установлен: {interval} эпизодов")

    def save_self_learning_state(self, path: str):
        """Сохранение состояния самообучения"""
        # Состояние сохраняется в базе данных, но можно добавить дополнительное сохранение
        logger.info(f"Состояние самообучения сохраняется в: {path}")
        
        analytics = self.get_learning_analytics()
        
        import json
        with open(os.path.join(path, "self_learning_analytics.json"), 'w', encoding='utf-8') as f:
            json.dump(analytics, f, ensure_ascii=False, indent=2)
        
        logger.info("Аналитика самообучения сохранена")

    def load_self_learning_state(self, path: str):
        """Загрузка состояния самообучения"""
        # Основное состояние загружается из базы данных при инициализации
        logger.info(f"Загрузка состояния самообучения из: {path}")
        
        # Можно добавить загрузку дополнительных данных если нужно