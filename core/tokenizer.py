import os
from transformers import AutoTokenizer
from typing import List, Dict, Union
from utils.logger import get_logger
logger = get_logger(__name__)

class TokenizerManager:
    """Менеджер токенизатора"""
    
    def __init__(self, model_name: str = "deepseek-ai/deepseek-llm-7b-base"):
        self.model_name = model_name
        self.tokenizer = None
        self._load_tokenizer()
    
    def _load_tokenizer(self):
        """Загрузка токенизатора"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            logger.info(f"Токенизатор загружен: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Ошибка загрузки токенизатора: {e}")
            raise
    
    def encode(self, text: str, max_length: int = 512, **kwargs) -> Dict:
        """Кодирование текста"""
        return self.tokenizer(
            text,
            truncation=True,
            padding='max_length' if kwargs.get('padding') else 'do_not_pad',
            max_length=max_length,
            return_tensors='pt',
            **kwargs
        )
    
    def decode(self, token_ids: List[int], **kwargs) -> str:
        """Декодирование токенов в текст"""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True, **kwargs)
    
    def batch_encode(self, texts: List[str], max_length: int = 512) -> Dict:
        """Пакетное кодирование"""
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt'
        )
    
    def get_vocab_size(self) -> int:
        """Получение размера словаря"""
        return len(self.tokenizer)
    
    def save(self, save_path: str):
        """Сохранение токенизатора"""
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Токенизатор сохранен в: {save_path}")
    
    def load(self, load_path: str):
        """Загрузка токенизатора из пути"""
        self.tokenizer = AutoTokenizer.from_pretrained(load_path)
        logger.info(f"Токенизатор загружен из: {load_path}")