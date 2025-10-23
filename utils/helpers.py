import json
import yaml
import os
import torch
from typing import Dict, Any, List, Optional
from datetime import datetime

def save_config(config: Dict[str, Any], file_path: str) -> bool:
    """
    Сохранение конфигурации в файл
    
    Args:
        config: Словарь с конфигурацией
        file_path: Путь к файлу
    
    Returns:
        True если успешно, False в противном случае
    """
    try:
        # Создаем директорию если не существует
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        if file_path.endswith('.json'):
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
        elif file_path.endswith(('.yaml', '.yml')):
            with open(file_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        else:
            raise ValueError("Поддерживаются только форматы JSON и YAML")
        
        return True
        
    except Exception as e:
        print(f"Ошибка сохранения конфигурации: {e}")
        return False

def load_config(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Загрузка конфигурации из файла
    
    Args:
        file_path: Путь к файлу
    
    Returns:
        Словарь с конфигурацией или None при ошибке
    """
    try:
        if not os.path.exists(file_path):
            print(f"Файл конфигурации не найден: {file_path}")
            return None
        
        if file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif file_path.endswith(('.yaml', '.yml')):
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        else:
            raise ValueError("Поддерживаются только форматы JSON и YAML")
            
    except Exception as e:
        print(f"Ошибка загрузки конфигурации: {e}")
        return None

def format_timestamp(timestamp: Optional[str] = None, 
                    format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    Форматирование временной метки
    
    Args:
        timestamp: Временная метка (если None - текущее время)
        format_str: Формат строки
    
    Returns:
        Отформатированная строка времени
    """
    if timestamp is None:
        dt = datetime.now()
    else:
        dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    
    return dt.strftime(format_str)

def get_device_info() -> Dict[str, Any]:
    """
    Получение информации об устройстве
    
    Returns:
        Словарь с информацией об устройстве
    """
    device_info = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
    }
    
    if device_info["cuda_available"]:
        device_info.update({
            "cuda_device_count": torch.cuda.device_count(),
            "current_cuda_device": torch.cuda.current_device(),
            "cuda_device_name": torch.cuda.get_device_name(),
            "cuda_memory_allocated": torch.cuda.memory_allocated() / 1024**3,  # GB
            "cuda_memory_reserved": torch.cuda.memory_reserved() / 1024**3,   # GB
        })
    
    return device_info

def safe_tensor_to_list(tensor: torch.Tensor) -> List:
    """
    Безопасное преобразование тензора в список
    
    Args:
        tensor: Входной тензор
    
    Returns:
        Список значений тензора
    """
    if tensor is None:
        return []
    
    try:
        # Перемещаем на CPU и преобразуем в numpy если нужно
        if tensor.device != torch.device('cpu'):
            tensor = tensor.cpu()
        
        # Для скалярных тензоров
        if tensor.dim() == 0:
            return [tensor.item()]
        
        return tensor.tolist()
        
    except Exception as e:
        print(f"Ошибка преобразования тензора: {e}")
        return []

def calculate_model_size(model: torch.nn.Module) -> Dict[str, float]:
    """
    Расчет размера модели
    
    Args:
        model: Модель PyTorch
    
    Returns:
        Словарь с размерами в разных единицах
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    
    return {
        "parameters_size_mb": param_size / 1024**2,
        "buffers_size_mb": buffer_size / 1024**2,
        "total_size_mb": size_all_mb,
        "total_size_gb": size_all_mb / 1024
    }

def create_directory_structure(base_path: str, structure: Dict[str, Any]) -> None:
    """
    Создание структуры директорий
    
    Args:
        base_path: Базовый путь
        structure: Словарь со структурой директорий
    """
    os.makedirs(base_path, exist_ok=True)
    
    for name, content in structure.items():
        path = os.path.join(base_path, name)
        
        if content is None:  # Просто директория
            os.makedirs(path, exist_ok=True)
        elif isinstance(content, dict):  # Вложенная структура
            create_directory_structure(path, content)
        elif isinstance(content, list):  # Файлы для создания
            os.makedirs(path, exist_ok=True)
            for file in content:
                if isinstance(file, str):
                    open(os.path.join(path, file), 'a').close()

def cleanup_old_checkpoints(checkpoint_dir: str, keep_last: int = 3) -> None:
    """
    Очистка старых чекпоинтов
    
    Args:
        checkpoint_dir: Директория с чекпоинтами
        keep_last: Сколько последних чекпоинтов оставить
    """
    if not os.path.exists(checkpoint_dir):
        return
    
    # Получаем все чекпоинты
    checkpoints = []
    for item in os.listdir(checkpoint_dir):
        if item.startswith('checkpoint-'):
            checkpoints.append(item)
    
    # Сортируем по номеру шага
    checkpoints.sort(key=lambda x: int(x.split('-')[1]))
    
    # Удаляем старые чекпоинты
    for checkpoint in checkpoints[:-keep_last]:
        import shutil
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint)
        shutil.rmtree(checkpoint_path)
        print(f"Удален чекпоинт: {checkpoint_path}")