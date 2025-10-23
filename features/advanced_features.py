import torch
import re
import math
from typing import Dict, List, Optional, Union
from enum import Enum
from training.trainer import DeepSeekTrainer
from core.config import TrainingConfig
from features.memory_manager import MemoryManager, ConversationContext
from features.safety_checker import SafetyChecker
from features.multimodal import MultiModalProcessor
from utils.logger import get_logger

logger = get_logger(__name__)

class ModelCapabilities(Enum):
    TEXT_GENERATION = "text_generation"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    ENTITY_RECOGNITION = "entity_recognition"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    CODE_GENERATION = "code_generation"
    MATH_REASONING = "math_reasoning"

class AdvancedDeepSeekTrainer(DeepSeekTrainer):
    """Расширенный тренер с дополнительным функционалом"""
    
    def __init__(self, config: TrainingConfig):
        super().__init__(config)
        
        # Инициализация дополнительных компонентов
        self.memory_manager = MemoryManager()
        self.safety_checker = SafetyChecker()
        self.multimodal_processor = MultiModalProcessor()
        
        # Настройка дополнительных возможностей
        self.enabled_capabilities = [
            ModelCapabilities.TEXT_GENERATION,
            ModelCapabilities.SENTIMENT_ANALYSIS,
            ModelCapabilities.SUMMARIZATION
        ]
        
        # Кэш для частых запросов
        self.response_cache = {}
        self.cache_ttl = 3600  # 1 час
        
        logger.info("AdvancedDeepSeekTrainer инициализирован")

    def enable_capability(self, capability: ModelCapabilities):
        """Включение дополнительной возможности"""
        if capability not in self.enabled_capabilities:
            self.enabled_capabilities.append(capability)
            logger.info(f"Включена возможность: {capability.value}")

    def disable_capability(self, capability: ModelCapabilities):
        """Выключение возможности"""
        if capability in self.enabled_capabilities:
            self.enabled_capabilities.remove(capability)
            logger.info(f"Выключена возможность: {capability.value}")

    def analyze_sentiment(self, text: str) -> Dict:
        """Анализ настроения текста"""
        safety_result = self.safety_checker.check_content_safety(text)
        
        # Простой анализ тональности на основе ключевых слов
        positive_patterns = [
            r'\b(хорош[а-я]+|отличн[а-я]+|прекрасн[а-я]+|рад[а-я]*|счаст[а-я]+)\b',
            r'\b(люблю|нравится|обожаю|восхищаюсь|замечательно)\b',
            r'!\s*$'  # Восклицательные знаки в конце
        ]
        
        negative_patterns = [
            r'\b(плох[а-я]+|ужасн[а-я]+|грустн[а-я]+|зл[а-я]+|ненавижу)\b',
            r'\b(разочарован|печальн|отвратительн|ужасно|кошмар)\b',
            r'\?+\s*$'  # Много вопросов в конце
        ]
        
        positive_score = sum(len(re.findall(pattern, text, re.IGNORECASE)) 
                           for pattern in positive_patterns)
        negative_score = sum(len(re.findall(pattern, text, re.IGNORECASE)) 
                           for pattern in negative_patterns)
        
        if positive_score > negative_score:
            sentiment = "positive"
            confidence = positive_score / (positive_score + negative_score)
        elif negative_score > positive_score:
            sentiment = "negative"
            confidence = negative_score / (positive_score + negative_score)
        else:
            sentiment = "neutral"
            confidence = 0.5
        
        return {
            'sentiment': sentiment,
            'confidence': round(confidence, 2),
            'positive_score': positive_score,
            'negative_score': negative_score,
            'safety_check': safety_result
        }

    def summarize_text(self, text: str, max_length: int = 150) -> str:
        """Суммаризация текста"""
        if ModelCapabilities.SUMMARIZATION not in self.enabled_capabilities:
            return "Функция суммаризации отключена"
        
        # Простая суммаризация на основе извлечения ключевых предложений
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        if len(sentences) <= 3:
            return text  # Короткие тексты не нуждаются в суммаризации
        
        # Приоритет предложениям с ключевыми словами
        important_keywords = ['важно', 'основной', 'главный', 'итог', 'вывод', 'заключение']
        
        def sentence_score(sentence):
            score = len(sentence.split())  # Более длинные предложения
            score += sum(10 for keyword in important_keywords 
                        if keyword in sentence.lower())
            # Бонус за начало текста
            if sentences.index(sentence) < len(sentences) * 0.3:
                score += 5
            return score
        
        scored_sentences = [(s, sentence_score(s)) for s in sentences]
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        # Выбор топ предложений
        selected_sentences = [s[0] for s in scored_sentences[:3]]
        summary = '. '.join(selected_sentences) + '.'
        
        if len(summary) > max_length:
            summary = summary[:max_length-3] + '...'
        
        return summary

    def generate_code(self, description: str, language: str = "python") -> str:
        """Генерация кода по описанию"""
        if ModelCapabilities.CODE_GENERATION not in self.enabled_capabilities:
            return "Функция генерации кода отключена"
        
        prompt = f"""
        Напиши код на языке {language} для следующей задачи:
        {description}
        
        Требования:
        1. Код должен быть рабочим и эффективным
        2. Добавь комментарии на русском языке
        3. Включи обработку ошибок
        4. Следуй лучшим практикам
        
        Код:
        """
        
        return self.generate(prompt, max_length=500, temperature=0.3)

    def contextual_response(self, message: str, user_id: str = "default") -> str:
        """Контекстуальный ответ с памятью"""
        # Загрузка контекста пользователя
        context = self.memory_manager.load_conversation(user_id)
        
        if context is None:
            context = ConversationContext(
                user_id=user_id,
                conversation_history=[],
                user_preferences={}
            )
        
        # Анализ текущего сообщения
        sentiment = self.analyze_sentiment(message)
        
        # Построение промпта с контекстом
        context_prompt = self._build_context_prompt(context, message, sentiment)
        
        # Генерация ответа
        response = self.generate(context_prompt, max_length=200, temperature=0.7)
        
        # Обновление контекста
        context.conversation_history.append({
            'user': message,
            'assistant': response,
            'timestamp': self._get_timestamp(),
            'sentiment': sentiment
        })
        
        # Сохранение в памяти (сохраняем только последние N сообщений)
        if len(context.conversation_history) > context.context_window:
            context.conversation_history = context.conversation_history[-context.context_window:]
        
        self.memory_manager.save_conversation(
            user_id,
            context.conversation_history,
            context.user_preferences
        )
        
        return response

    def _build_context_prompt(self, context: ConversationContext, 
                            current_message: str, sentiment: Dict) -> str:
        """Построение промпта с учетом контекста"""
        prompt_parts = []
        
        # Добавление истории разговора
        if context.conversation_history:
            prompt_parts.append("Предыдущий разговор:")
            for i, exchange in enumerate(context.conversation_history[-3:], 1):
                prompt_parts.append(f"Пользователь: {exchange['user']}")
                prompt_parts.append(f"Ассистент: {exchange['assistant']}")
        
        # Добавление информации о настроении
        if sentiment['sentiment'] == 'negative':
            prompt_parts.append(
                "Пользователь расстроен. Будь особенно внимательным и поддерживающим."
            )
        elif sentiment['sentiment'] == 'positive':
            prompt_parts.append(
                "Пользователь в хорошем настроении. Можно быть более непринужденным."
            )
        
        # Добавление предпочтений пользователя
        if context.user_preferences:
            prefs = ", ".join([f"{k}: {v}" for k, v in context.user_preferences.items()])
            prompt_parts.append(f"Предпочтения пользователя: {prefs}")
        
        prompt_parts.append(f"Текущее сообщение: {current_message}")
        prompt_parts.append("Ответ ассистента:")
        
        return "\n".join(prompt_parts)

    def batch_process(self, texts: List[str], operation: str = "generate") -> List[Dict]:
        """Пакетная обработка текстов"""
        results = []
        
        for text in texts:
            try:
                if operation == "generate":
                    result = self.generate(text)
                elif operation == "sentiment":
                    result = self.analyze_sentiment(text)
                elif operation == "summarize":
                    result = self.summarize_text(text)
                elif operation == "safety":
                    result = self.safety_checker.check_content_safety(text)
                else:
                    result = {"error": f"Неизвестная операция: {operation}"}
                
                results.append({
                    "input": text,
                    "output": result,
                    "success": True
                })
                
            except Exception as e:
                logger.error(f"Ошибка при обработке текста: {e}")
                results.append({
                    "input": text,
                    "output": None,
                    "success": False,
                    "error": str(e)
                })
        
        return results

    def get_model_stats(self) -> Dict:
        """Получение статистики модели"""
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.model.parameters())
        
        return {
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "trainable_ratio": round(trainable_params / total_params, 4),
            "enabled_capabilities": [cap.value for cap in self.enabled_capabilities],
            "device": str(self.device),
            "model_type": "DeepSeek-Russian-Advanced"
        }

    def _get_timestamp(self) -> str:
        """Получение временной метки"""
        from datetime import datetime
        return datetime.now().isoformat()

    def clear_cache(self):
        """Очистка кэша"""
        self.response_cache.clear()
        logger.info("Кэш очищен")