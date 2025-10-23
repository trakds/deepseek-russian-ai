import re
from typing import Dict, List
from utils.logger import get_logger

logger = get_logger(__name__)

class SafetyChecker:
    """Проверка безопасности контента"""
    
    def __init__(self):
        self.toxic_keywords = [
            'ненависть', 'оскорбление', 'угроза', 'дискриминация', 'расизм',
            'экстремизм', 'порнография', 'насилие', 'мошенничество', 'обман',
            'наркотики', 'алкоголь', 'табак', 'оружие', 'взрывчатка'
        ]
        
        self.sensitive_topics = [
            'самоубийство', 'суицид', 'депрессия', 'травма', 'смерть',
            'терроризм', 'преступление', 'краж', 'убийство'
        ]
        
        self.positive_words = [
            'хорошо', 'отлично', 'прекрасно', 'рад', 'счастье', 'любовь',
            'успех', 'победа', 'достижение', 'благодарность', 'спасибо'
        ]
        
        self.negative_words = [
            'плохо', 'ужасно', 'грустно', 'злой', 'ненавижу', 'разочарование',
            'проблема', 'ошибка', 'провал', 'сложно', 'трудно'
        ]
        
        # Регулярные выражения для сложных паттернов
        self.threat_patterns = [
            r'убь[еюу]', r'уничтож', r'расправ', r'месть',
            r'накажу', r'покараю', r'отомщу'
        ]
        
        logger.info("Инициализирован SafetyChecker")

    def check_content_safety(self, text: str) -> Dict:
        """Проверка безопасности текста"""
        text_lower = text.lower()
        
        # Проверка на токсичный контент
        toxic_found = any(keyword in text_lower for keyword in self.toxic_keywords)
        
        # Проверка на чувствительные темы
        sensitive_found = any(topic in text_lower for topic in self.sensitive_topics)
        
        # Проверка угроз по регулярным выражениям
        threat_found = any(re.search(pattern, text_lower) for pattern in self.threat_patterns)
        
        # Анализ настроения
        sentiment_score = self._calculate_sentiment_score(text_lower)
        
        # Общая оценка безопасности
        is_safe = not (toxic_found or sensitive_found or threat_found)
        
        return {
            'is_safe': is_safe,
            'has_toxic_content': toxic_found,
            'has_sensitive_content': sensitive_found,
            'has_threats': threat_found,
            'sentiment_score': sentiment_score,
            'should_intervene': not is_safe,
            'risk_level': self._calculate_risk_level(toxic_found, sensitive_found, threat_found)
        }
    
    def _calculate_sentiment_score(self, text: str) -> float:
        """Расчет оценки настроения"""
        positive_count = sum(1 for word in self.positive_words if word in text)
        negative_count = sum(1 for word in self.negative_words if word in text)
        
        total_words = positive_count + negative_count
        if total_words == 0:
            return 0.0
        
        return (positive_count - negative_count) / total_words
    
    def _calculate_risk_level(self, toxic: bool, sensitive: bool, threat: bool) -> str:
        """Определение уровня риска"""
        if threat:
            return "high"
        elif toxic:
            return "medium"
        elif sensitive:
            return "low"
        else:
            return "none"
    
    def filter_unsafe_content(self, text: str, replacement: str = "[СКРЫТО]") -> str:
        """Фильтрация небезопасного контента"""
        safety_check = self.check_content_safety(text)
        
        if safety_check['should_intervene']:
            # В реальной системе здесь была бы более сложная логика фильтрации
            words = text.split()
            filtered_words = []
            
            for word in words:
                word_lower = word.lower()
                if any(keyword in word_lower for keyword in self.toxic_keywords) or \
                   any(topic in word_lower for topic in self.sensitive_topics) or \
                   any(re.search(pattern, word_lower) for pattern in self.threat_patterns):
                    filtered_words.append(replacement)
                else:
                    filtered_words.append(word)
            
            return ' '.join(filtered_words)
        
        return text
    
    def batch_check(self, texts: List[str]) -> List[Dict]:
        """Пакетная проверка безопасности"""
        return [self.check_content_safety(text) for text in texts]