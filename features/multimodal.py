import os
import json
import csv
from typing import Dict, List, Optional
from datetime import datetime

from utils.logger import get_logger
logger = get_logger(__name__)

class MultiModalProcessor:
    """Обработка мультимодальных данных"""
    
    def __init__(self):
        self.supported_formats = {
            '.txt': self._read_text_file,
            '.json': self._read_json_file,
            '.csv': self._read_csv_file,
            '.pdf': self._read_pdf_file
        }
        
        logger.info("Инициализирован MultiModalProcessor")

    def process_document(self, file_path: str) -> Dict:
        """Обработка документа"""
        try:
            if not os.path.exists(file_path):
                return {
                    'success': False,
                    'error': f"Файл не найден: {file_path}",
                    'file_path': file_path
                }
            
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext not in self.supported_formats:
                return {
                    'success': False,
                    'error': f"Неподдерживаемый формат: {file_ext}",
                    'supported_formats': list(self.supported_formats.keys())
                }
            
            # Извлечение текста
            content = self.supported_formats[file_ext](file_path)
            
            # Анализ содержимого
            analysis = self._analyze_content(content)
            
            return {
                'success': True,
                'file_path': file_path,
                'file_type': file_ext,
                'content': content,
                'analysis': analysis,
                'processed_at': self._get_timestamp()
            }
            
        except Exception as e:
            logger.error(f"Ошибка обработки файла {file_path}: {e}")
            return {
                'success': False,
                'error': str(e),
                'file_path': file_path
            }
    
    def _read_text_file(self, file_path: str) -> str:
        """Чтение текстового файла"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _read_json_file(self, file_path: str) -> str:
        """Чтение JSON файла"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return json.dumps(data, ensure_ascii=False, indent=2)
    
    def _read_csv_file(self, file_path: str) -> str:
        """Чтение CSV файла"""
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            lines = []
            for row in reader:
                lines.append(', '.join(row))
            return '\n'.join(lines)
    
    def _read_pdf_file(self, file_path: str) -> str:
        """Чтение PDF файла (заглушка)"""
        # В реальной реализации здесь будет использование библиотеки like PyPDF2
        return f"[PDF содержимое из {file_path} - требуется установка PyPDF2 для полной поддержки]"
    
    def _analyze_content(self, content: str) -> Dict:
        """Анализ содержимого"""
        words = content.split()
        sentences = content.split('.')
        
        return {
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'avg_sentence_length': len(words) / max(1, len(sentences)),
            'language': self._detect_language(content),
            'has_code': any(keyword in content for keyword in ['def ', 'class ', 'import ', 'function '])
        }
    
    def _detect_language(self, text: str) -> str:
        """Простое определение языка"""
        russian_chars = sum(1 for char in text if 'а' <= char <= 'я' or 'А' <= char <= 'Я')
        english_chars = sum(1 for char in text if 'a' <= char <= 'z' or 'A' <= char <= 'Z')
        
        if russian_chars > english_chars:
            return 'russian'
        elif english_chars > russian_chars:
            return 'english'
        else:
            return 'mixed'
    
    def _get_timestamp(self) -> str:
        """Получение временной метки"""
        return datetime.now().isoformat()
    
    def batch_process(self, file_paths: List[str]) -> List[Dict]:
        """Пакетная обработка файлов"""
        return [self.process_document(file_path) for file_path in file_paths]
    
    def get_supported_formats(self) -> List[str]:
        """Получение списка поддерживаемых форматов"""
        return list(self.supported_formats.keys())