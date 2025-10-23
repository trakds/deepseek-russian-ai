import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from typing import List, Optional, Dict, Any

# Исправлены импорты - относительные пути
from core.model import DeepSeekForCausalLM, DeepSeekModelConfig
from core.tokenizer import TokenizerManager
from core.config import TrainingConfig
from training.data_processor import DataProcessor
from training.lora_config import get_lora_config
from utils.logger import get_logger

logger = get_logger(__name__)

class DeepSeekTrainer:
    """Тренер для обучения модели DeepSeek"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Используется устройство: {self.device}")
        
        self._setup_components()
    
    def _setup_components(self):
        """Инициализация компонентов"""
        # Токенизатор
        self.tokenizer_manager = TokenizerManager()
        self.tokenizer = self.tokenizer_manager.tokenizer
        
        # Модель
        model_config = DeepSeekModelConfig()
        self.model = DeepSeekForCausalLM(model_config)
        
        # LoRA
        if self.config.use_lora:
            from peft import get_peft_model
            lora_config = get_lora_config(
                r=self.config.lora_r,
                alpha=self.config.lora_alpha,
                dropout=self.config.lora_dropout
            )
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        
        self.model.to(self.device)
        
        # Процессор данных
        self.data_processor = DataProcessor(self.tokenizer, self.config.max_length)
        
        logger.info("Компоненты тренера инициализированы")
    
    def train(self, train_texts: List[str], val_texts: Optional[List[str]] = None) -> Dict[str, List[float]]:
        """Обучение модели"""
        logger.info("Начало обучения...")
        
        # Подготовка данных
        train_loader = self.data_processor.create_dataloader(
            train_texts, self.config.batch_size
        )
        
        val_loader = None
        if val_texts:
            val_loader = self.data_processor.create_dataloader(
                val_texts, self.config.batch_size, shuffle=False
            )
        
        # Оптимизатор и scheduler
        optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        total_steps = len(train_loader) * self.config.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Обучение
        self.model.train()
        train_losses = []
        val_losses = []
        global_step = 0
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"Эпоха {epoch + 1}/{self.config.num_epochs}")
            epoch_loss = 0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")
            for batch_idx, batch in enumerate(progress_bar):
                optimizer.zero_grad()
                
                # Перемещение данных на устройство
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs['loss']
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                
                epoch_loss += loss.item()
                global_step += 1
                
                # Логирование
                if global_step % self.config.logging_steps == 0:
                    avg_loss = epoch_loss / (batch_idx + 1)
                    progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
                    train_losses.append(avg_loss)
                
                # Сохранение checkpoint
                if global_step % self.config.save_steps == 0:
                    self.save_checkpoint(global_step)
            
            # Валидация
            if val_loader:
                val_loss = self._evaluate(val_loader)
                val_losses.append(val_loss)
                logger.info(f"Validation Loss после эпохи {epoch + 1}: {val_loss:.4f}")
        
        # Сохранение финальной модели
        self.save_model(self.config.output_dir)
        logger.info("Обучение завершено!")
        
        return {
            "train_losses": train_losses,
            "val_losses": val_losses
        }
    
    def _evaluate(self, val_loader: DataLoader) -> float:
        """Оценка модели"""
        self.model.eval()
        total_loss = 0
        total_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs['loss'].item()
                total_batches += 1
        
        self.model.train()
        return total_loss / total_batches if total_batches > 0 else 0
    
    def generate(self, prompt: str, max_length: int = 100, **kwargs) -> str:
        """Генерация текста"""
        self.model.eval()
        
        encoding = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoding["input_ids"].to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                max_length=max_length,
                **kwargs
            )
        
        generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return generated_text
    
    def save_model(self, output_dir: str):
        """Сохранение модели"""
        os.makedirs(output_dir, exist_ok=True)
        
        if self.config.use_lora:
            self.model.save_pretrained(output_dir)
        else:
            torch.save(self.model.state_dict(), f"{output_dir}/pytorch_model.bin")
        
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Модель сохранена в: {output_dir}")
    
    def save_checkpoint(self, step: int):
        """Сохранение checkpoint"""
        checkpoint_dir = f"{self.config.output_dir}/checkpoint-{step}"
        self.save_model(checkpoint_dir)
        logger.info(f"Checkpoint сохранен: {checkpoint_dir}")
    
    def load_model(self, model_path: str):
        """Загрузка модели"""
        if self.config.use_lora:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, model_path)
        else:
            state_dict = torch.load(f"{model_path}/pytorch_model.bin", map_location=self.device)
            self.model.load_state_dict(state_dict)
        
        self.tokenizer = self.tokenizer_manager.load(model_path)
        logger.info(f"Модель загружена из: {model_path}")

class AdvancedDeepSeekTrainer(DeepSeekTrainer):
    """Расширенный тренер с дополнительными возможностями"""
    
    def __init__(self, config: TrainingConfig):
        super().__init__(config)
        self.capabilities = set()
        self.conversation_history = {}  # Инициализация истории диалога
    
    def enable_capability(self, capability):
        """Включение дополнительной возможности"""
        self.capabilities.add(capability)
        logger.info(f"Включена возможность: {capability}")
    
    def train_with_advanced_features(self, train_texts: List[str], **kwargs):
        """Обучение с расширенными функциями"""
        return self.train(train_texts, **kwargs)
    
    def contextual_response(self, prompt: str, user_id: str = "default", use_context: bool = True, **kwargs) -> str:
        """Генерация контекстного ответа"""
        try:
            # Если включено использование контекста, добавляем историю
            if use_context:
                # Получаем историю диалога для пользователя
                user_history = self.conversation_history.get(user_id, [])
                # Добавляем последние 3 сообщения к промпту
                if user_history:
                    context = "\n".join(user_history[-3:])
                    enhanced_prompt = f"Контекст:\n{context}\n\nТекущее сообщение: {prompt}"
                else:
                    enhanced_prompt = prompt
                
                # Сохраняем текущий промпт в историю
                user_history.append(f"Пользователь: {prompt}")
                self.conversation_history[user_id] = user_history
            else:
                enhanced_prompt = prompt
            
            # Генерация ответа
            response = self.generate(enhanced_prompt, **kwargs)
            
            # Сохраняем ответ в историю
            if use_context:
                user_history = self.conversation_history.get(user_id, [])
                user_history.append(f"Ассистент: {response}")
                if len(user_history) > 10:  # Ограничиваем историю
                    user_history = user_history[-10:]
                self.conversation_history[user_id] = user_history
            
            return response
            
        except Exception as e:
            logger.error(f"Ошибка в contextual_response: {e}")
            return "Извините, произошла ошибка при генерации ответа."
    
    # ДОБАВЛЕННЫЕ МЕТОДЫ ДЛЯ СОВМЕСТИМОСТИ С ИНТЕРФЕЙСОМ:
    def analyze_sentiment(self, text: str) -> Dict:
        """Анализ настроения текста (заглушка)"""
        try:
            # Простая реализация анализа настроения
            positive_words = ['хорош', 'отличн', 'прекрасн', 'замечательн', 'рад', 'счастлив']
            negative_words = ['плох', 'ужасн', 'грустн', 'печальн', 'зл', 'разочарован']
            
            text_lower = text.lower()
            positive_count = sum(1 for word in positive_words if word in text_lower)
            negative_count = sum(1 for word in negative_words if word in text_lower)
            
            if positive_count > negative_count:
                sentiment = "positive"
                confidence = min(0.9, positive_count / 10)
            elif negative_count > positive_count:
                sentiment = "negative" 
                confidence = min(0.9, negative_count / 10)
            else:
                sentiment = "neutral"
                confidence = 0.5
                
            return {
                "sentiment": sentiment,
                "confidence": round(confidence, 2),
                "positive_words": positive_count,
                "negative_words": negative_count
            }
        except Exception as e:
            logger.error(f"Ошибка анализа настроения: {e}")
            return {"sentiment": "neutral", "confidence": 0.5, "error": str(e)}
    
    def summarize_text(self, text: str) -> str:
        """Суммаризация текста (заглушка)"""
        try:
            # Простая суммаризация - берем первые 3 предложения
            sentences = text.split('.')
            summary = '. '.join(sentences[:3]) + '.'
            return summary if len(summary) > 10 else text[:100] + "..."
        except Exception as e:
            logger.error(f"Ошибка суммаризации: {e}")
            return text[:150] + "..."
    
    def generate_code(self, description: str, language: str = "python") -> str:
        """Генерация кода (заглушка)"""
        try:
            prompt = f"Напиши код на {language} для: {description}"
            return self.generate(prompt, max_length=200)
        except Exception as e:
            logger.error(f"Ошибка генерации кода: {e}")
            return f"# Ошибка генерации кода: {e}"
    
    def get_model_stats(self) -> Dict:
        """Получение статистики модели"""
        return {
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "device": str(self.device),
            "model_type": "DeepSeekForCausalLM"
        }
    
    def batch_process(self, texts: List[str], operation: str = "generate") -> List[Dict]:
        """Пакетная обработка текстов"""
        results = []
        for text in texts:
            try:
                if operation == "generate":
                    output = self.generate(text)
                elif operation == "sentiment":
                    output = self.analyze_sentiment(text)
                elif operation == "summarize":
                    output = self.summarize_text(text)
                else:
                    output = {"error": f"Неизвестная операция: {operation}"}
                
                results.append({
                    "input": text,
                    "output": output,
                    "success": True
                })
            except Exception as e:
                results.append({
                    "input": text,
                    "output": f"Ошибка: {e}",
                    "success": False
                })
        
        return results
    
    @property
    def enabled_capabilities(self):
        """Получение включенных возможностей"""
        return list(self.capabilities)
    
    @property
    def memory_manager(self):
        """Заглушка для memory_manager"""
        class MockMemoryManager:
            def load_conversation(self, user_id):
                return None
            def save_conversation(self, user_id, history, preferences):
                pass
            def get_user_ids(self):
                return []
            class ConversationContext:
                def __init__(self, user_id, conversation_history, user_preferences):
                    self.user_id = user_id
                    self.conversation_history = conversation_history
                    self.user_preferences = user_preferences
                    self.context_window = 5
                    self.created_at = "2024-01-01"
        
        return MockMemoryManager()
    
    @property
    def safety_checker(self):
        """Заглушка для safety_checker"""
        class MockSafetyChecker:
            def check_content_safety(self, text):
                return {
                    "is_safe": True,
                    "confidence": 0.9,
                    "flagged_categories": []
                }
        
        return MockSafetyChecker()
    
    @property
    def multimodal_processor(self):
        """Заглушка для multimodal_processor"""
        class MockMultimodalProcessor:
            def process_document(self, file_path):
                return {
                    "success": False,
                    "error": "Multimodal processing not implemented",
                    "file_path": file_path
                }
        
        return MockMultimodalProcessor()