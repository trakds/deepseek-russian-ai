import torch
import json
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional

# Исправлен импорт - относительный путь
from utils.logger import get_logger

logger = get_logger(__name__)

class TextDataset(Dataset):
    """Датасет для текстовых данных"""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoding['input_ids'].flatten()
        }

class DataProcessor:
    """Процессор данных для обучения"""
    
    def __init__(self, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def create_dataloader(self, texts: List[str], batch_size: int = 4, 
                         shuffle: bool = True) -> DataLoader:
        """Создание DataLoader"""
        dataset = TextDataset(texts, self.tokenizer, self.max_length)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train_val_split(self, texts: List[str], train_ratio: float = 0.9) -> tuple:
        """Разделение на train/validation"""
        split_idx = int(len(texts) * train_ratio)
        train_texts = texts[:split_idx]
        val_texts = texts[split_idx:]
        
        logger.info(f"Данные разделены: {len(train_texts)} train, {len(val_texts)} val")
        return train_texts, val_texts
    
    def load_from_json(self, file_path: str) -> List[str]:
        """Загрузка данных из JSON файла"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and 'texts' in data:
                return data['texts']
            else:
                raise ValueError("Неверный формат JSON файла")
                
        except Exception as e:
            logger.error(f"Ошибка загрузки данных из {file_path}: {e}")
            return []
    
    def preprocess_text(self, text: str) -> str:
        """Предобработка текста"""
        # Удаление лишних пробелов
        text = ' '.join(text.split())
        # Добавление точки в конце если нет
        if not text.endswith(('.', '!', '?')):
            text += '.'
        return text
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Пакетная предобработка текстов"""
        return [self.preprocess_text(text) for text in texts]