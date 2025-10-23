#!/usr/bin/env python3
"""
Главный запускаемый файл для DeepSeek Russian AI
"""

import os
import sys
import argparse
import logging
from typing import List, Dict, Optional

# Настройка базового логирования
logging.basicConfig(level=logging.INFO)

# Добавляем текущую директорию в путь Python
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Инициализация логгера до импортов
logger = logging.getLogger(__name__)

try:
    from core.config import TrainingConfig
    from training.trainer import AdvancedDeepSeekTrainer
    from features.advanced_features import ModelCapabilities
    from interface.unified_interface import UnifiedDeepSeekInterface
    from interface.api_server import create_app
    from utils.logger import setup_logging
    from utils.helpers import get_device_info
except ImportError as e:
    logger.error(f"Ошибка импорта: {e}")
    logger.error("Проверьте структуру проекта и установку зависимостей: pip install -r requirements.txt")
    sys.exit(1)

class DeepSeekApplication:
    """Главное приложение DeepSeek Russian AI"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config = self._load_config()
        self.trainer = None
        self.interface = None
        self.setup_complete = False
        
        # Настройка логирования
        setup_logging(
            level=getattr(self.config, 'log_level', 20),  # 20 = INFO
            log_file=getattr(self.config, 'log_file', 'logs/deepseek.log')
        )
        
        logger.info("DeepSeek Russian AI Application инициализирован")
    
    def _load_config(self) -> TrainingConfig:
        """Загрузка конфигурации"""
        if self.config_path and os.path.exists(self.config_path):
            from utils.helpers import load_config
            config_dict = load_config(self.config_path)
            if config_dict:
                return TrainingConfig(**config_dict)
        
        # Конфигурация по умолчанию
        return TrainingConfig()
    
    def setup(self) -> bool:
        """Настройка приложения"""
        try:
            logger.info("Настройка приложения...")
            
            # Создание необходимых директорий
            os.makedirs("models", exist_ok=True)
            os.makedirs("logs", exist_ok=True)
            os.makedirs("data", exist_ok=True)
            
            # Инициализация тренера
            self.trainer = AdvancedDeepSeekTrainer(self.config)
            
            # Включение дополнительных возможностей
            self.trainer.enable_capability(ModelCapabilities.SUMMARIZATION)
            self.trainer.enable_capability(ModelCapabilities.CODE_GENERATION)
            self.trainer.enable_capability(ModelCapabilities.SENTIMENT_ANALYSIS)
            
            # Инициализация интерфейса
            self.interface = UnifiedDeepSeekInterface(self.trainer)
            
            self.setup_complete = True
            logger.info("Приложение успешно настроено")
            
            # Логирование информации об устройстве
            device_info = get_device_info()
            logger.info(f"Информация об устройстве: {device_info}")
            
            return True
            
        except Exception as e:
            logger.error(f"Ошибка настройки приложения: {e}")
            return False
    
    def train_model(self, data_path: str, **kwargs) -> Dict:
        """Обучение модели"""
        if not self.setup_complete:
            logger.error("Приложение не настроено. Вызовите setup() сначала.")
            return {"success": False, "error": "Приложение не настроено"}
        
        try:
            logger.info(f"Загрузка данных из {data_path}")
            
            # Загрузка данных
            from training.data_processor import DataProcessor
            processor = DataProcessor(self.trainer.tokenizer)
            texts = processor.load_from_json(data_path)
            
            if not texts:
                return {"success": False, "error": "Не удалось загрузить данные"}
            
            logger.info(f"Загружено {len(texts)} примеров для обучения")
            
            # Обучение
            result = self.interface.train(texts, **kwargs)
            
            if result.get('success'):
                logger.info("Обучение успешно завершено")
            else:
                logger.error(f"Ошибка обучения: {result.get('error')}")
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка обучения модели: {e}")
            return {"success": False, "error": str(e)}
    
    def interactive_chat(self):
        """Интерактивный чат режим"""
        if not self.setup_complete:
            logger.error("Приложение не настроено. Вызовите setup() сначала.")
            return
        
        print("\n" + "="*50)
        print("DeepSeek Russian AI - Интерактивный режим")
        print("Введите 'выход' для завершения")
        print("Введите 'статус' для информации о системе")
        print("="*50)
        
        user_id = input("Введите ваш ID пользователя (или нажмите Enter для анонимного): ").strip()
        if not user_id:
            user_id = "anonymous"
        
        print(f"Привет! Я ваш AI ассистент. Как я могу помочь? (пользователь: {user_id})")
        
        while True:
            try:
                user_input = input("\nВы: ").strip()
                
                if user_input.lower() in ['выход', 'exit', 'quit']:
                    break
                elif user_input.lower() in ['статус', 'status']:
                    status = self.interface.get_system_status()
                    print("\nСтатус системы:")
                    for key, value in status.items():
                        print(f"  {key}: {value}")
                    continue
                elif user_input.lower() in ['очистить', 'clear']:
                    print("\n" + "="*30)
                    continue
                
                if not user_input:
                    continue
                
                # Генерация ответа
                response = self.interface.generate_text(
                    user_input, 
                    user_id=user_id,
                    use_context=True
                )
                
                print(f"Ассистент: {response}")
                
            except KeyboardInterrupt:
                print("\n\nЗавершение работы...")
                break
            except Exception as e:
                print(f"Ошибка: {e}")
    
    def run_api_server(self, host: str = "0.0.0.0", port: int = 8000):
        """Запуск API сервера"""
        if not self.setup_complete:
            logger.error("Приложение не настроено. Вызовите setup() сначала.")
            return
        
        logger.info(f"Запуск API сервера на {host}:{port}")
        
        app = create_app()
        import uvicorn
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info"
        )
    
    def demo_capabilities(self):
        """Демонстрация возможностей системы"""
        if not self.setup_complete:
            logger.error("Приложение не настроено. Вызовите setup() сначала.")
            return
        
        print("\n" + "="*50)
        print("Демонстрация возможностей DeepSeek Russian AI")
        print("="*50)
        
        demo_texts = [
            "Привет! Расскажи о своих возможностях.",
            "Сегодня отличный день для программирования!",
            "Мне грустно, потому что идет дождь.",
            "Напиши функцию для вычисления факториала на Python",
            "Кратко summarise возможности искусственного интеллекта"
        ]
        
        for text in demo_texts:
            print(f"\nВход: {text}")
            
            # Генерация
            response = self.interface.generate_text(text, use_context=False)
            print(f"Генерация: {response}")
            
            # Анализ настроения
            sentiment = self.interface.analyze_text(text, "sentiment")
            print(f"Настроение: {sentiment['sentiment']} (уверенность: {sentiment['confidence']})")
            
            print("-" * 50)
    
    def get_system_info(self) -> Dict:
        """Получение информации о системе"""
        if not self.setup_complete:
            return {"error": "Система не инициализирована"}
        
        system_status = self.interface.get_system_status()
        device_info = get_device_info()
        
        return {
            "system_status": system_status,
            "device_info": device_info,
            "config": self.config.to_dict()
        }

def main():
    """Главная функция"""
    parser = argparse.ArgumentParser(description="DeepSeek Russian AI Application")
    
    parser.add_argument(
        '--mode', 
        choices=['train', 'chat', 'api', 'demo', 'info'],
        default='chat',
        help='Режим работы (по умолчанию: chat)'
    )
    
    parser.add_argument(
        '--config', 
        type=str,
        help='Путь к файлу конфигурации'
    )
    
    parser.add_argument(
        '--data', 
        type=str,
        default='data/training_data.json',
        help='Путь к данным для обучения'
    )
    
    parser.add_argument(
        '--host', 
        type=str,
        default='0.0.0.0',
        help='Хост для API сервера'
    )
    
    parser.add_argument(
        '--port', 
        type=int,
        default=8000,
        help='Порт для API сервера'
    )
    
    args = parser.parse_args()
    
    # Создание и настройка приложения
    app = DeepSeekApplication(args.config)
    
    if not app.setup():
        logger.error("Не удалось настроить приложение. Завершение работы.")
        return 1
    
    # Выполнение в зависимости от режима
    if args.mode == 'train':
        result = app.train_model(args.data)
        if not result.get('success'):
            return 1
    
    elif args.mode == 'chat':
        app.interactive_chat()
    
    elif args.mode == 'api':
        app.run_api_server(args.host, args.port)
    
    elif args.mode == 'demo':
        app.demo_capabilities()
    
    elif args.mode == 'info':
        info = app.get_system_info()
        import json
        print(json.dumps(info, ensure_ascii=False, indent=2))
    
    return 0

if __name__ == "__main__":
    exit(main())