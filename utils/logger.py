import logging
import sys
import os
from datetime import datetime
from typing import Optional

def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> None:
    """
    Настройка логирования для всего приложения
    
    Args:
        level: Уровень логирования
        log_file: Путь к файлу для записи логов
        format_string: Формат строки логов
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Создаем форматтер
    formatter = logging.Formatter(format_string)
    
    # Настраиваем корневой логгер
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # Очищаем существующие обработчики
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Консольный обработчик
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Файловый обработчик (если указан)
    if log_file:
        # Создаем директорию если не существует
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Устанавливаем уровень для библиотек
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    logging.getLogger("peft").setLevel(logging.WARNING)

def get_logger(name: str) -> logging.Logger:
    """
    Получение логгера с указанным именем
    
    Args:
        name: Имя логгера (обычно __name__)
    
    Returns:
        Настроенный логгер
    """
    return logging.getLogger(name)

class PerformanceLogger:
    """Логгер для измерения производительности"""
    
    def __init__(self, name: str = "performance"):
        self.logger = get_logger(name)
        self.timers = {}
    
    def start_timer(self, operation: str):
        """Запуск таймера для операции"""
        self.timers[operation] = datetime.now()
        self.logger.debug(f"Начало операции: {operation}")
    
    def stop_timer(self, operation: str) -> float:
        """Остановка таймера и возврат времени выполнения"""
        if operation not in self.timers:
            self.logger.warning(f"Таймер для операции '{operation}' не был запущен")
            return 0.0
        
        start_time = self.timers[operation]
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        self.logger.info(f"Операция '{operation}' завершена за {duration:.2f} секунд")
        del self.timers[operation]
        
        return duration
    
    def log_memory_usage(self):
        """Логирование использования памяти"""
        try:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            
            self.logger.info(
                f"Использование памяти: "
                f"RSS: {memory_info.rss / 1024 / 1024:.1f} MB, "
                f"VMS: {memory_info.vms / 1024 / 1024:.1f} MB"
            )
        except ImportError:
            self.logger.debug("psutil не установлен, пропуск логирования памяти")

# Глобальный экземпляр логгера производительности
performance_logger = PerformanceLogger()