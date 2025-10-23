from typing import Dict, List, Optional, Union
from abc import ABC, abstractmethod
import torch
from features.advanced_features import AdvancedDeepSeekTrainer, ModelCapabilities
from core.config import TrainingConfig
from utils.logger import get_logger

logger = get_logger(__name__)

class IDeepSeekInterface(ABC):
    """Интерфейс для всех компонентов DeepSeek"""
    
    @abstractmethod
    def generate_text(self, prompt: str, **kwargs) -> str:
        pass
    
    @abstractmethod
    def analyze_text(self, text: str, analysis_type: str) -> Dict:
        pass
    
    @abstractmethod
    def train(self, data: List[str], **kwargs) -> Dict:
        pass

class UnifiedDeepSeekInterface(IDeepSeekInterface):
    """
    Унифицированный интерфейс, предоставляющий единую точку доступа 
    ко всем функциям системы
    """
    
    def __init__(self, trainer: AdvancedDeepSeekTrainer):
        self.trainer = trainer
        self.logger = get_logger(__name__)
        self.logger.info("UnifiedDeepSeekInterface инициализирован")
    
    def generate_text(self, prompt: str, **kwargs) -> str:
        """Генерация текста через единый интерфейс"""
        user_id = kwargs.get('user_id', 'default')
        use_context = kwargs.get('use_context', True)
        max_length = kwargs.get('max_length', 200)
        temperature = kwargs.get('temperature', 0.7)
        
        try:
            if use_context:
                result = self.trainer.contextual_response(prompt, user_id)
            else:
                result = self.trainer.generate(
                    prompt, 
                    max_length=max_length, 
                    temperature=temperature
                )
            
            self.logger.debug(f"Сгенерирован ответ для пользователя {user_id}")
            return result
            
        except Exception as e:
            self.logger.error(f"Ошибка генерации текста: {e}")
            return "Извините, произошла ошибка при генерации ответа."
    
    def analyze_text(self, text: str, analysis_type: str = "sentiment") -> Dict:
        """Анализ текста через единый интерфейс"""
        try:
            if analysis_type == "sentiment":
                return self.trainer.analyze_sentiment(text)
            elif analysis_type == "safety":
                return self.trainer.safety_checker.check_content_safety(text)
            elif analysis_type == "summary":
                return {"summary": self.trainer.summarize_text(text)}
            elif analysis_type == "all":
                return self._comprehensive_analysis(text)
            else:
                return {"error": f"Неизвестный тип анализа: {analysis_type}"}
                
        except Exception as e:
            self.logger.error(f"Ошибка анализа текста: {e}")
            return {"error": str(e)}
    
    def _comprehensive_analysis(self, text: str) -> Dict:
        """Комплексный анализ текста"""
        sentiment = self.trainer.analyze_sentiment(text)
        safety = self.trainer.safety_checker.check_content_safety(text)
        summary = self.trainer.summarize_text(text)
        
        return {
            "sentiment_analysis": sentiment,
            "safety_check": safety,
            "summary": summary,
            "word_count": len(text.split()),
            "character_count": len(text)
        }
    
    def train(self, data: List[str], **kwargs) -> Dict:
        """Обучение через единый интерфейс"""
        try:
            # Предобработка данных
            processed_data = [self._preprocess_training_text(text) for text in data]
            
            # Обучение модели
            result = self.trainer.train(processed_data, **kwargs)
            
            self.logger.info(f"Обучение завершено на {len(data)} примерах")
            return {
                "success": True,
                "processed_examples": len(processed_data),
                "training_result": result
            }
            
        except Exception as e:
            self.logger.error(f"Ошибка обучения: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def generate_code(self, description: str, language: str = "python") -> str:
        """Генерация кода через единый интерфейс"""
        try:
            return self.trainer.generate_code(description, language)
        except Exception as e:
            self.logger.error(f"Ошибка генерации кода: {e}")
            return f"Ошибка генерации кода: {e}"
    
    def process_document(self, file_path: str) -> Dict:
        """Обработка документа через единый интерфейс"""
        try:
            return self.trainer.multimodal_processor.process_document(file_path)
        except Exception as e:
            self.logger.error(f"Ошибка обработки документа: {e}")
            return {"success": False, "error": str(e)}
    
    def get_conversation_history(self, user_id: str) -> Optional[Dict]:
        """Получение истории разговоров"""
        try:
            context = self.trainer.memory_manager.load_conversation(user_id)
            if context:
                return {
                    'user_id': context.user_id,
                    'history': context.conversation_history,
                    'preferences': context.user_preferences,
                    'context_window': context.context_window,
                    'created_at': context.created_at
                }
            return None
        except Exception as e:
            self.logger.error(f"Ошибка получения истории: {e}")
            return None
    
    def update_user_preferences(self, user_id: str, preferences: Dict):
        """Обновление предпочтений пользователя"""
        try:
            context = self.trainer.memory_manager.load_conversation(user_id)
            if context is None:
                context = self.trainer.memory_manager.ConversationContext(
                    user_id=user_id,
                    conversation_history=[],
                    user_preferences=preferences
                )
            else:
                context.user_preferences.update(preferences)
            
            self.trainer.memory_manager.save_conversation(
                user_id,
                context.conversation_history,
                context.user_preferences
            )
            self.logger.info(f"Обновлены предпочтения для пользователя {user_id}")
            
        except Exception as e:
            self.logger.error(f"Ошибка обновления предпочтений: {e}")
    
    def get_system_status(self) -> Dict:
        """Получение статуса системы"""
        try:
            model_stats = self.trainer.get_model_stats()
            capabilities = [cap.value for cap in self.trainer.enabled_capabilities]
            
            return {
                'system': {
                    'status': 'active',
                    'version': '1.0.0',
                    'interface_type': 'UnifiedDeepSeekInterface'
                },
                'model': model_stats,
                'capabilities': {
                    'enabled': capabilities,
                    'available': [cap.value for cap in ModelCapabilities]
                },
                'memory': {
                    'users_count': len(self.trainer.memory_manager.get_user_ids())
                }
            }
        except Exception as e:
            self.logger.error(f"Ошибка получения статуса: {e}")
            return {'error': str(e)}
    
    def enable_feature(self, feature: str) -> bool:
        """Включение функции"""
        try:
            feature_map = {
                'summarization': ModelCapabilities.SUMMARIZATION,
                'code_generation': ModelCapabilities.CODE_GENERATION,
                'sentiment_analysis': ModelCapabilities.SENTIMENT_ANALYSIS,
                'translation': ModelCapabilities.TRANSLATION
            }
            
            if feature in feature_map:
                self.trainer.enable_capability(feature_map[feature])
                self.logger.info(f"Включена функция: {feature}")
                return True
            else:
                self.logger.warning(f"Неизвестная функция: {feature}")
                return False
                
        except Exception as e:
            self.logger.error(f"Ошибка включения функции: {e}")
            return False
    
    def batch_operation(self, texts: List[str], operation: str = "generate") -> List[Dict]:
        """Пакетная операция"""
        return self.trainer.batch_process(texts, operation)
    
    def _preprocess_training_text(self, text: str) -> str:
        """Предобработка текста для обучения"""
        # Удаление лишних пробелов
        text = ' '.join(text.split())
        # Обеспечение завершенности предложения
        if not text.endswith(('.', '!', '?')):
            text += '.'
        return text

# Адаптер для совместимости со старым кодом
class LegacyAdapter:
    """Адаптер для обратной совместимости со старым кодом"""
    
    def __init__(self, unified_interface: UnifiedDeepSeekInterface):
        self.interface = unified_interface
        self.logger = get_logger(__name__)
        self.logger.info("LegacyAdapter инициализирован")
    
    def simple_chat(self, message: str) -> str:
        """Простой чат (старый метод)"""
        return self.interface.generate_text(message, use_context=False)
    
    def train_model(self, texts: List[str]) -> bool:
        """Простое обучение (старый метод)"""
        result = self.interface.train(texts)
        return result.get('success', False)
    
    def get_response(self, input_text: str) -> str:
        """Получение ответа (старый метод)"""
        return self.interface.generate_text(input_text)
    
    def batch_process_old(self, texts: List[str]) -> List[str]:
        """Пакетная обработка (старый метод)"""
        results = self.interface.batch_operation(texts, "generate")
        return [result['output'] if result['success'] else "Ошибка" for result in results]