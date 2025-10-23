import torch
import numpy as np
import json
import os
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import sqlite3
from collections import defaultdict, deque
import re

from utils.logger import get_logger
from features.memory_manager import MemoryManager
from features.safety_checker import SafetyChecker

logger = get_logger(__name__)

class LearningStrategy(Enum):
    ACTIVE_LEARNING = "active_learning"
    REINFORCEMENT_LEARNING = "reinforcement_learning"
    META_LEARNING = "meta_learning"
    CONTRASTIVE_LEARNING = "contrastive_learning"

class ThoughtProcess(Enum):
    REASONING = "reasoning"
    CRITICAL_THINKING = "critical_thinking"
    CREATIVE_THINKING = "creative_thinking"
    REFLECTIVE_THINKING = "reflective_thinking"

@dataclass
class LearningEpisode:
    """Эпизод обучения с мета-информацией"""
    id: str
    input_text: str
    output_text: str
    feedback_score: float
    learning_strategy: LearningStrategy
    thought_process: ThoughtProcess
    confidence: float
    timestamp: str
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)

@dataclass
class MetaLearningState:
    """Состояние мета-обучения модели"""
    total_episodes: int
    successful_episodes: int
    average_confidence: float
    learning_progress: Dict[str, float]  # прогресс по разным темам
    preferred_strategies: List[LearningStrategy]
    knowledge_gaps: List[str]
    last_updated: str
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)

class SelfLearningManager:
    """Менеджер самообучения и мета-мышления"""
    
    def __init__(self, model, tokenizer, db_path: str = "self_learning.db"):
        self.model = model
        self.tokenizer = tokenizer
        self.db_path = db_path
        self.safety_checker = SafetyChecker()
        
        # Состояние обучения
        self.learning_episodes = deque(maxlen=1000)  # Кольцевой буфер эпизодов
        self.meta_learning_state = MetaLearningState(
            total_episodes=0,
            successful_episodes=0,
            average_confidence=0.0,
            learning_progress={},
            preferred_strategies=[LearningStrategy.ACTIVE_LEARNING],
            knowledge_gaps=[],
            last_updated=datetime.now().isoformat()
        )
        
        # Статистика обучения
        self.learning_stats = {
            "episodes_processed": 0,
            "knowledge_acquisitions": 0,
            "strategy_adjustments": 0,
            "confidence_improvements": 0
        }
        
        self._init_database()
        self._load_learning_state()
        
        logger.info("SelfLearningManager инициализирован")

    def _init_database(self):
        """Инициализация базы данных для самообучения"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Таблица эпизодов обучения
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS learning_episodes (
                id TEXT PRIMARY KEY,
                input_text TEXT,
                output_text TEXT,
                feedback_score REAL,
                learning_strategy TEXT,
                thought_process TEXT,
                confidence REAL,
                timestamp TEXT,
                metadata TEXT
            )
        ''')
        
        # Таблица состояния мета-обучения
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS meta_learning_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                state_data TEXT,
                created_at TEXT
            )
        ''')
        
        # Таблица знаний модели
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT,
                knowledge TEXT,
                confidence REAL,
                source TEXT,
                verified BOOLEAN,
                created_at TEXT,
                updated_at TEXT
            )
        ''')
        
        conn.commit()
        conn.close()

    def _load_learning_state(self):
        """Загрузка состояния обучения из базы данных"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Загрузка эпизодов
            cursor.execute('SELECT * FROM learning_episodes ORDER BY timestamp DESC LIMIT 1000')
            for row in cursor.fetchall():
                episode = LearningEpisode(
                    id=row[0],
                    input_text=row[1],
                    output_text=row[2],
                    feedback_score=row[3],
                    learning_strategy=LearningStrategy(row[4]),
                    thought_process=ThoughtProcess(row[5]),
                    confidence=row[6],
                    timestamp=row[7],
                    metadata=json.loads(row[8])
                )
                self.learning_episodes.append(episode)
            
            # Загрузка состояния мета-обучения
            cursor.execute('SELECT state_data FROM meta_learning_state ORDER BY id DESC LIMIT 1')
            result = cursor.fetchone()
            if result:
                state_data = json.loads(result[0])
                self.meta_learning_state = MetaLearningState.from_dict(state_data)
            
            conn.close()
            logger.info(f"Загружено {len(self.learning_episodes)} эпизодов обучения")
            
        except Exception as e:
            logger.error(f"Ошибка загрузки состояния обучения: {e}")

    def process_with_metacognition(self, prompt: str, context: Dict = None) -> Dict[str, Any]:
        """
        Обработка запроса с мета-познанием и саморефлексией
        """
        logger.info(f"Обработка с мета-познанием: {prompt[:100]}...")
        
        # Анализ запроса и выбор стратегии мышления
        thinking_strategy = self._select_thinking_strategy(prompt, context)
        learning_strategy = self._select_learning_strategy(prompt)
        
        # Генерация с мета-мышлением
        result = self._generate_with_metathinking(
            prompt, 
            thinking_strategy, 
            learning_strategy,
            context
        )
        
        # Самооценка и рефлексия
        reflection = self._self_reflect(prompt, result['response'], thinking_strategy)
        result.update(reflection)
        
        # Обновление состояния обучения
        self._update_learning_state(prompt, result, thinking_strategy, learning_strategy)
        
        return result

    def _select_thinking_strategy(self, prompt: str, context: Dict = None) -> ThoughtProcess:
        """Выбор стратегии мышления на основе анализа запроса"""
        
        # Анализ типа запроса
        prompt_lower = prompt.lower()
        
        # Критическое мышление для сложных вопросов
        critical_keywords = ['почему', 'как работает', 'объясни', 'проанализируй', 'сравни']
        if any(keyword in prompt_lower for keyword in critical_keywords):
            return ThoughtProcess.CRITICAL_THINKING
        
        # Творческое мышление для генеративных задач
        creative_keywords = ['придумай', 'создай', 'вообрази', 'напиши историю', 'сгенерируй']
        if any(keyword in prompt_lower for keyword in creative_keywords):
            return ThoughtProcess.CREATIVE_THINKING
        
        # Рефлексивное мышление для личных или философских вопросов
        reflective_keywords = ['что думаешь', 'твое мнение', 'как считаешь', 'философия']
        if any(keyword in prompt_lower for keyword in reflective_keywords):
            return ThoughtProcess.REFLECTIVE_THINKING
        
        # Стандартное логическое мышление
        return ThoughtProcess.REASONING

    def _select_learning_strategy(self, prompt: str) -> LearningStrategy:
        """Выбор стратегии обучения на основе истории"""
        
        # Анализ пробелов в знаниях
        knowledge_gaps = self._identify_knowledge_gaps(prompt)
        
        if knowledge_gaps:
            return LearningStrategy.ACTIVE_LEARNING
        
        # Если низкая уверенность в похожих запросах
        similar_episodes = self._find_similar_episodes(prompt)
        if similar_episodes and all(ep.confidence < 0.7 for ep in similar_episodes):
            return LearningStrategy.REINFORCEMENT_LEARNING
        
        return LearningStrategy.META_LEARNING

    def _generate_with_metathinking(self, prompt: str, thinking_strategy: ThoughtProcess,
                                  learning_strategy: LearningStrategy, context: Dict = None) -> Dict[str, Any]:
        """Генерация ответа с мета-мышлением"""
        
        # Создание расширенного промпта с мета-инструкциями
        meta_prompt = self._build_meta_prompt(prompt, thinking_strategy, learning_strategy, context)
        
        try:
            # Генерация ответа
            if hasattr(self.model, 'generate'):
                inputs = self.tokenizer(meta_prompt, return_tensors="pt", max_length=1024, truncation=True)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        inputs.input_ids,
                        max_length=min(2048, inputs.input_ids.shape[1] + 500),
                        temperature=0.8 if thinking_strategy == ThoughtProcess.CREATIVE_THINKING else 0.7,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Удаляем оригинальный промпт из ответа
                response = response.replace(meta_prompt, "").strip()
            else:
                # Fallback для простой генерации
                response = f"Ответ на: {prompt} [Мышление: {thinking_strategy.value}]"
            
            # Оценка уверенности
            confidence = self._estimate_confidence(prompt, response, thinking_strategy)
            
            return {
                'response': response,
                'thinking_strategy': thinking_strategy.value,
                'learning_strategy': learning_strategy.value,
                'confidence': confidence,
                'meta_prompt_used': len(meta_prompt) > len(prompt)
            }
            
        except Exception as e:
            logger.error(f"Ошибка генерации с мета-мышлением: {e}")
            return {
                'response': "Извините, возникла ошибка при обработке запроса.",
                'thinking_strategy': thinking_strategy.value,
                'learning_strategy': learning_strategy.value,
                'confidence': 0.1,
                'error': str(e)
            }

    def _build_meta_prompt(self, prompt: str, thinking_strategy: ThoughtProcess,
                          learning_strategy: LearningStrategy, context: Dict = None) -> str:
        """Построение мета-промпта с инструкциями мышления"""
        
        thinking_instructions = {
            ThoughtProcess.REASONING: """
            Ты должен логически рассуждать шаг за шагом. 
            Разбей проблему на части, проанализируй каждую, затем синтезируй ответ.
            Будь последовательным и обоснуй свои выводы.
            """,
            
            ThoughtProcess.CRITICAL_THINKING: """
            Примени критическое мышление. 
            Вопрос все допущения, рассмотри альтернативные perspectives, 
            оцени доказательства, и приди к обоснованному заключению.
            Будь скептичен но конструктивен.
            """,
            
            ThoughtProcess.CREATIVE_THINKING: """
            Прояви творческое мышление. 
            Генерируй оригинальные идеи, мысли нестандартно, 
            комбинируй концепции неожиданными способами.
            Будь инновационным и вдохновляющим.
            """,
            
            ThoughtProcess.REFLECTIVE_THINKING: """
            Используй рефлексивное мышление. 
            Проанализируй свои собственные мыслительные процессы,
            учись на прошлом опыте, рассматривай более широкий контекст.
            Будь самоосознающим и мудрым.
            """
        }
        
        learning_instructions = {
            LearningStrategy.ACTIVE_LEARNING: """
            [АКТИВНОЕ ОБУЧЕНИЕ]
            Ты активно учишься на этом взаимодействии. 
            Идентифицируй пробелы в знаниях и старайся их заполнить.
            Задавай себе уточняющие вопросы.
            """,
            
            LearningStrategy.REINFORCEMENT_LEARNING: """
            [ОБУЧЕНИЕ С ПОДКРЕПЛЕНИЕМ]
            Ты улучшаешь свои ответы на основе обратной связи.
            Оцени качество своего ответа и скорректируй подход.
            """,
            
            LearningStrategy.META_LEARNING: """
            [МЕТА-ОБУЧЕНИЕ]
            Ты учишься как лучше учиться.
            Анализируй эффективность своих мыслительных стратегий.
            Оптимизируй свои learning processes.
            """
        }
        
        base_prompt = f"""
        [МЕТА-МЫШЛЕНИЕ АКТИВИРОВАНО]
        
        СТРАТЕГИЯ МЫШЛЕНИЯ: {thinking_strategy.value}
        {thinking_instructions[thinking_strategy]}
        
        СТРАТЕГИЯ ОБУЧЕНИЯ: {learning_strategy.value}
        {learning_instructions[learning_strategy]}
        
        КОНТЕКСТ: {context if context else 'Нет дополнительного контекста'}
        
        ЗАПРОС ПОЛЬЗОВАТЕЛЯ: {prompt}
        
        ПРОЦЕСС МЫШЛЕНИЯ:
        1. Сначала проанализируй запрос и определи ключевые аспекты
        2. Примени выбранную стратегию мышления
        3. Сгенерируй обоснованный ответ
        4. Оцени качество своего ответа
        
        ОТВЕТ:
        """
        
        return base_prompt.strip()

    def _self_reflect(self, prompt: str, response: str, thinking_strategy: ThoughtProcess) -> Dict[str, Any]:
        """Саморефлексия и оценка качества ответа"""
        
        # Анализ качества ответа
        quality_metrics = self._analyze_response_quality(prompt, response)
        
        # Идентификация пробелов в знаниях
        knowledge_gaps = self._identify_knowledge_gaps_from_interaction(prompt, response)
        
        # Оценка эффективности стратегии мышления
        strategy_effectiveness = self._evaluate_thinking_strategy(prompt, response, thinking_strategy)
        
        return {
            'self_reflection': {
                'quality_metrics': quality_metrics,
                'identified_knowledge_gaps': knowledge_gaps,
                'strategy_effectiveness': strategy_effectiveness,
                'improvement_suggestions': self._generate_improvement_suggestions(quality_metrics)
            }
        }

    def _analyze_response_quality(self, prompt: str, response: str) -> Dict[str, float]:
        """Анализ качества ответа по различным метрикам"""
        
        metrics = {}
        
        # Релевантность
        prompt_words = set(prompt.lower().split())
        response_words = set(response.lower().split())
        common_words = prompt_words.intersection(response_words)
        metrics['relevance'] = len(common_words) / max(1, len(prompt_words))
        
        # Полнота (длина ответа относительно запроса)
        metrics['completeness'] = min(1.0, len(response) / max(1, len(prompt) * 2))
        
        # Уверенность (на основе языковых паттернов)
        confidence_indicators = ['я уверен', 'определенно', 'конечно', 'безусловно']
        uncertainty_indicators = ['возможно', 'может быть', 'не уверен', 'предполагаю']
        
        confidence_score = sum(1 for indicator in confidence_indicators if indicator in response.lower())
        uncertainty_score = sum(1 for indicator in uncertainty_indicators if indicator in response.lower())
        
        metrics['linguistic_confidence'] = confidence_score / max(1, confidence_score + uncertainty_score)
        
        # Структура (наличие маркеров структуры)
        structure_indicators = ['во-первых', 'во-вторых', 'с одной стороны', 'в заключение']
        metrics['structure'] = sum(1 for indicator in structure_indicators if indicator in response.lower()) / 3
        
        return metrics

    def _identify_knowledge_gaps_from_interaction(self, prompt: str, response: str) -> List[str]:
        """Идентификация пробелов в знаниях на основе взаимодействия"""
        
        gaps = []
        prompt_lower = prompt.lower()
        
        # Поиск тем, где ответ был избегающим или неполным
        avoidance_patterns = [
            'не могу ответить', 'не знаю', 'не имею информации', 
            'требует дополнительного исследования'
        ]
        
        if any(pattern in response.lower() for pattern in avoidance_patterns):
            # Извлекаем тему из запроса
            topic_keywords = self._extract_topics(prompt)
            gaps.extend(topic_keywords)
        
        # Анализ конкретных предметных областей
        domain_keywords = {
            'программирование': ['код', 'алгоритм', 'функция', 'класс'],
            'наука': ['физика', 'химия', 'биология', 'математика'],
            'история': ['исторический', 'прошлое', 'событие', 'дата'],
            'философия': ['философия', 'этика', 'мораль', 'смысл']
        }
        
        for domain, keywords in domain_keywords.items():
            if any(keyword in prompt_lower for keyword in keywords):
                if domain not in self.meta_learning_state.learning_progress:
                    gaps.append(domain)
                elif self.meta_learning_state.learning_progress[domain] < 0.7:
                    gaps.append(f"{domain} (низкая уверенность)")
        
        return gaps

    def _evaluate_thinking_strategy(self, prompt: str, response: str, 
                                  strategy: ThoughtProcess) -> Dict[str, Any]:
        """Оценка эффективности стратегии мышления"""
        
        # Простая эвристическая оценка
        response_quality = self._analyze_response_quality(prompt, response)
        overall_quality = sum(response_quality.values()) / len(response_quality)
        
        effectiveness = {
            'strategy_used': strategy.value,
            'quality_score': overall_quality,
            'suitable_for_prompt': self._is_strategy_suitable(prompt, strategy),
            'improvement_needed': overall_quality < 0.6
        }
        
        return effectiveness

    def _is_strategy_suitable(self, prompt: str, strategy: ThoughtProcess) -> bool:
        """Проверка подходит ли стратегия для данного запроса"""
        
        prompt_lower = prompt.lower()
        
        if strategy == ThoughtProcess.CRITICAL_THINKING:
            return any(word in prompt_lower for word in ['почему', 'объясни', 'проанализируй'])
        elif strategy == ThoughtProcess.CREATIVE_THINKING:
            return any(word in prompt_lower for word in ['придумай', 'создай', 'вообрази'])
        elif strategy == ThoughtProcess.REFLECTIVE_THINKING:
            return any(word in prompt_lower for word in ['мнение', 'думаешь', 'считаешь'])
        
        return True  # Reasoning подходит для большинства запросов

    def _estimate_confidence(self, prompt: str, response: str, strategy: ThoughtProcess) -> float:
        """Оценка уверенности в ответе"""
        
        # Базовая уверенность на основе стратегии
        base_confidence = {
            ThoughtProcess.REASONING: 0.7,
            ThoughtProcess.CRITICAL_THINKING: 0.6,
            ThoughtProcess.CREATIVE_THINKING: 0.5,
            ThoughtProcess.REFLECTIVE_THINKING: 0.8
        }.get(strategy, 0.5)
        
        # Корректировка на основе качества ответа
        quality_metrics = self._analyze_response_quality(prompt, response)
        quality_score = sum(quality_metrics.values()) / len(quality_metrics)
        
        # Корректировка на основе похожих эпизодов
        similar_confidence = self._get_similar_episodes_confidence(prompt)
        
        final_confidence = (base_confidence + quality_score + similar_confidence) / 3
        return min(1.0, max(0.1, final_confidence))

    def _get_similar_episodes_confidence(self, prompt: str) -> float:
        """Получение уверенности из похожих эпизодов"""
        similar_episodes = self._find_similar_episodes(prompt)
        if not similar_episodes:
            return 0.5
        
        return sum(ep.confidence for ep in similar_episodes) / len(similar_episodes)

    def _find_similar_episodes(self, prompt: str, max_episodes: int = 5) -> List[LearningEpisode]:
        """Поиск похожих эпизодов обучения"""
        if not self.learning_episodes:
            return []
        
        # Простой поиск по ключевым словам
        prompt_words = set(prompt.lower().split())
        similar_episodes = []
        
        for episode in list(self.learning_episodes)[-100:]:  # Последние 100 эпизодов
            episode_words = set(episode.input_text.lower().split())
            common_words = prompt_words.intersection(episode_words)
            
            if len(common_words) >= max(2, len(prompt_words) * 0.3):
                similar_episodes.append(episode)
            
            if len(similar_episodes) >= max_episodes:
                break
        
        return similar_episodes

    def _identify_knowledge_gaps(self, prompt: str) -> List[str]:
        """Идентификация пробелов в знаниях на основе запроса"""
        gaps = []
        
        # Анализ тематики запроса
        topics = self._extract_topics(prompt)
        
        for topic in topics:
            if topic not in self.meta_learning_state.learning_progress:
                gaps.append(topic)
            elif self.meta_learning_state.learning_progress[topic] < 0.5:
                gaps.append(f"{topic} (низкая уверенность)")
        
        return gaps

    def _extract_topics(self, text: str) -> List[str]:
        """Извлечение тем из текста"""
        topics = []
        
        # Простая эвристика для извлечения тем
        topic_patterns = {
            'программирование': r'\b(код|программир|алгоритм|функция|класс)\w*\b',
            'наука': r'\b(наук|физик|хими|биолог|математик)\w*\b',
            'история': r'\b(истори|прошлое|событие|дата)\w*\b',
            'философия': r'\b(философ|этик|мораль|смысл)\w*\b',
            'технологии': r'\b(технолог|ии|искусствен|компьютер)\w*\b'
        }
        
        text_lower = text.lower()
        for topic, pattern in topic_patterns.items():
            if re.search(pattern, text_lower):
                topics.append(topic)
        
        return topics

    def _generate_improvement_suggestions(self, quality_metrics: Dict[str, float]) -> List[str]:
        """Генерация предложений по улучшению"""
        suggestions = []
        
        if quality_metrics.get('relevance', 0) < 0.6:
            suggestions.append("Улучшить релевантность ответов запросам")
        
        if quality_metrics.get('completeness', 0) < 0.5:
            suggestions.append("Предоставлять более полные ответы")
        
        if quality_metrics.get('linguistic_confidence', 0) < 0.4:
            suggestions.append("Повысить уверенность в формулировках")
        
        if quality_metrics.get('structure', 0) < 0.3:
            suggestions.append("Улучшить структурирование ответов")
        
        return suggestions

    def _update_learning_state(self, prompt: str, result: Dict, 
                             thinking_strategy: ThoughtProcess, 
                             learning_strategy: LearningStrategy):
        """Обновление состояния обучения на основе нового эпизода"""
        
        # Создание нового эпизода обучения
        episode = LearningEpisode(
            id=f"ep_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
            input_text=prompt,
            output_text=result['response'],
            feedback_score=result.get('confidence', 0.5),
            learning_strategy=learning_strategy,
            thought_process=thinking_strategy,
            confidence=result.get('confidence', 0.5),
            timestamp=datetime.now().isoformat(),
            metadata={
                'quality_metrics': result.get('self_reflection', {}).get('quality_metrics', {}),
                'knowledge_gaps': result.get('self_reflection', {}).get('identified_knowledge_gaps', []),
                'strategy_effectiveness': result.get('self_reflection', {}).get('strategy_effectiveness', {})
            }
        )
        
        # Добавление в историю
        self.learning_episodes.append(episode)
        
        # Обновление мета-состояния
        self.meta_learning_state.total_episodes += 1
        
        if result.get('confidence', 0) > 0.7:
            self.meta_learning_state.successful_episodes += 1
        
        # Обновление прогресса по темам
        topics = self._extract_topics(prompt)
        for topic in topics:
            current_progress = self.meta_learning_state.learning_progress.get(topic, 0.0)
            new_progress = current_progress + (result.get('confidence', 0) * 0.1)
            self.meta_learning_state.learning_progress[topic] = min(1.0, new_progress)
        
        # Обновление предпочтительных стратегий
        effectiveness = result.get('self_reflection', {}).get('strategy_effectiveness', {})
        if effectiveness.get('quality_score', 0) > 0.7:
            if thinking_strategy not in self.meta_learning_state.preferred_strategies:
                self.meta_learning_state.preferred_strategies.append(thinking_strategy)
        
        # Обновление пробелов в знаниях
        new_gaps = result.get('self_reflection', {}).get('identified_knowledge_gaps', [])
        self.meta_learning_state.knowledge_gaps = list(set(self.meta_learning_state.knowledge_gaps + new_gaps))[:10]  # Ограничение
        
        self.meta_learning_state.last_updated = datetime.now().isoformat()
        
        # Сохранение в базу данных
        self._save_learning_episode(episode)
        self._save_meta_learning_state()
        
        self.learning_stats['episodes_processed'] += 1
        logger.info(f"Эпизод обучения сохранен. Всего: {self.learning_stats['episodes_processed']}")

    def _save_learning_episode(self, episode: LearningEpisode):
        """Сохранение эпизода обучения в базу данных"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO learning_episodes 
                (id, input_text, output_text, feedback_score, learning_strategy, 
                 thought_process, confidence, timestamp, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                episode.id,
                episode.input_text,
                episode.output_text,
                episode.feedback_score,
                episode.learning_strategy.value,
                episode.thought_process.value,
                episode.confidence,
                episode.timestamp,
                json.dumps(episode.metadata, ensure_ascii=False)
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Ошибка сохранения эпизода обучения: {e}")

    def _save_meta_learning_state(self):
        """Сохранение состояния мета-обучения"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO meta_learning_state (state_data, created_at)
                VALUES (?, ?)
            ''', (
                json.dumps(self.meta_learning_state.to_dict(), ensure_ascii=False),
                datetime.now().isoformat()
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Ошибка сохранения состояния мета-обучения: {e}")

    def get_learning_analytics(self) -> Dict[str, Any]:
        """Получение аналитики обучения"""
        recent_episodes = list(self.learning_episodes)[-50:]  # Последние 50 эпизодов
        
        if not recent_episodes:
            return {"message": "Нет данных для анализа"}
        
        # Базовая статистика
        analytics = {
            "total_episodes": self.meta_learning_state.total_episodes,
            "success_rate": self.meta_learning_state.successful_episodes / max(1, self.meta_learning_state.total_episodes),
            "average_confidence": self.meta_learning_state.average_confidence,
            "learning_stats": self.learning_stats,
            "preferred_strategies": [strategy.value for strategy in self.meta_learning_state.preferred_strategies],
            "knowledge_gaps": self.meta_learning_state.knowledge_gaps,
            "learning_progress": self.meta_learning_state.learning_progress
        }
        
        # Анализ по стратегиям мышления
        strategy_analysis = {}
        for strategy in ThoughtProcess:
            strategy_episodes = [ep for ep in recent_episodes if ep.thought_process == strategy]
            if strategy_episodes:
                strategy_analysis[strategy.value] = {
                    "count": len(strategy_episodes),
                    "average_confidence": sum(ep.confidence for ep in strategy_episodes) / len(strategy_episodes),
                    "success_rate": sum(1 for ep in strategy_episodes if ep.confidence > 0.7) / len(strategy_episodes)
                }
        
        analytics["strategy_analysis"] = strategy_analysis
        
        # Тенденции обучения
        recent_confidences = [ep.confidence for ep in recent_episodes]
        if len(recent_confidences) >= 10:
            analytics["learning_trend"] = "улучшение" if recent_confidences[-1] > recent_confidences[0] else "стабильность"
        else:
            analytics["learning_trend"] = "недостаточно данных"
        
        return analytics

    def active_learning_session(self, topics: List[str] = None, duration_minutes: int = 30):
        """
        Активная сессия самообучения по определенным темам
        """
        logger.info(f"Запуск активного обучения по темам: {topics}")
        
        if not topics:
            topics = self.meta_learning_state.knowledge_gaps[:3]  # Топ-3 пробела
        
        end_time = datetime.now() + timedelta(minutes=duration_minutes)
        questions_generated = 0
        concepts_learned = 0
        
        while datetime.now() < end_time:
            try:
                # Генерация учебного вопроса
                topic = topics[questions_generated % len(topics)]
                learning_question = self._generate_learning_question(topic)
                
                if learning_question:
                    # Обработка вопроса с мета-мышлением
                    result = self.process_with_metacognition(learning_question)
                    
                    if result.get('confidence', 0) > 0.6:
                        concepts_learned += 1
                    
                    questions_generated += 1
                    
                    # Пауза между вопросами
                    import time
                    time.sleep(2)
                
            except Exception as e:
                logger.error(f"Ошибка в сессии активного обучения: {e}")
                break
        
        logger.info(f"Активное обучение завершено. Вопросов: {questions_generated}, Изучено концепций: {concepts_learned}")
        
        return {
            "session_duration_minutes": duration_minutes,
            "questions_generated": questions_generated,
            "concepts_learned": concepts_learned,
            "topics_covered": topics
        }

    def _generate_learning_question(self, topic: str) -> str:
        """Генерация учебного вопроса по теме"""
        
        question_templates = {
            'программирование': [
                f"Объясни концепцию {topic} в программировании",
                f"Как работает {topic} в компьютерных науках?",
                f"Приведи пример использования {topic} в коде"
            ],
            'наука': [
                f"Объясни научную концепцию {topic}",
                f"Как работает {topic} в природе?",
                f"Какое значение имеет {topic} в науке?"
            ],
            'история': [
                f"Расскажи о историческом аспекте {topic}",
                f"Какое значение имело {topic} в истории?",
                f"Как развивалось {topic} со временем?"
            ],
            'философия': [
                f"Объясни философскую концепцию {topic}",
                f"Как разные философы рассматривали {topic}?",
                f"Какое значение имеет {topic} в философии?"
            ]
        }
        
        # Выбор шаблона на основе темы
        for domain, templates in question_templates.items():
            if domain in topic.lower():
                import random
                return random.choice(templates)
        
        # Шаблон по умолчанию
        return f"Объясни концепцию {topic}"

    def optimize_thinking_strategies(self):
        """Оптимизация стратегий мышления на основе накопленного опыта"""
        logger.info("Оптимизация стратегий мышления...")
        
        analytics = self.get_learning_analytics()
        strategy_analysis = analytics.get("strategy_analysis", {})
        
        # Поиск наиболее эффективных стратегий
        effective_strategies = []
        for strategy, data in strategy_analysis.items():
            if data.get("success_rate", 0) > 0.7 and data.get("average_confidence", 0) > 0.6:
                effective_strategies.append(strategy)
        
        # Обновление предпочтительных стратегий
        if effective_strategies:
            self.meta_learning_state.preferred_strategies = [
                ThoughtProcess(strategy) for strategy in effective_strategies
            ]
            logger.info(f"Обновлены предпочтительные стратегии: {effective_strategies}")
        
        return {
            "optimized_strategies": effective_strategies,
            "previous_strategies": [s.value for s in self.meta_learning_state.preferred_strategies]
        }