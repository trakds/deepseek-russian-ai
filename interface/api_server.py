from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
from datetime import datetime
import os

from features.advanced_features import AdvancedDeepSeekTrainer
from core.config import TrainingConfig
from interface.unified_interface import UnifiedDeepSeekInterface
from utils.logger import get_logger

logger = get_logger(__name__)

# Модели запросов Pydantic
class ChatRequest(BaseModel):
    message: str
    user_id: str = "anonymous"
    use_context: bool = True
    max_length: int = 200
    temperature: float = 0.7

class CodeRequest(BaseModel):
    description: str
    language: str = "python"

class AnalysisRequest(BaseModel):
    text: str
    analysis_type: str = "sentiment"  # sentiment, safety, summary, all

class BatchRequest(BaseModel):
    texts: List[str]
    operation: str = "generate"  # generate, sentiment, summarize, safety

class TrainingRequest(BaseModel):
    texts: List[str]
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-5

class PreferenceUpdate(BaseModel):
    user_id: str
    preferences: Dict

# Глобальные переменные приложения
app = FastAPI(
    title="DeepSeek Russian AI API",
    description="API для русскоязычной AI модели DeepSeek с расширенными возможностями",
    version="1.0.0"
)

# Глобальные экземпляры
trainer = None
interface = None

def get_interface():
    """Dependency для получения интерфейса"""
    if interface is None:
        raise HTTPException(status_code=503, detail="Сервис не инициализирован")
    return interface

@app.on_event("startup")
async def startup_event():
    """Инициализация при запуске"""
    global trainer, interface
    
    try:
        logger.info("Запуск инициализации API сервера...")
        
        # Конфигурация
        config = TrainingConfig(
            use_lora=True,
            output_dir="./api-model",
            num_epochs=3
        )
        
        # Инициализация тренера
        trainer = AdvancedDeepSeekTrainer(config)
        
        # Включение дополнительных возможностей
        from ..features.advanced_features import ModelCapabilities
        trainer.enable_capability(ModelCapabilities.SUMMARIZATION)
        trainer.enable_capability(ModelCapabilities.CODE_GENERATION)
        trainer.enable_capability(ModelCapabilities.SENTIMENT_ANALYSIS)
        
        # Инициализация интерфейса
        interface = UnifiedDeepSeekInterface(trainer)
        
        logger.info("API сервер успешно инициализирован")
        
    except Exception as e:
        logger.error(f"Ошибка инициализации API сервера: {e}")
        raise

@app.get("/")
async def root():
    """Корневой endpoint"""
    return {
        "message": "DeepSeek Russian AI API",
        "version": "1.0.0",
        "status": "active",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check(interface: UnifiedDeepSeekInterface = Depends(get_interface)):
    """Проверка здоровья сервиса"""
    status = interface.get_system_status()
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "system_info": status
    }

@app.post("/chat")
async def chat_endpoint(
    request: ChatRequest, 
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для чата"""
    try:
        response = interface.generate_text(
            prompt=request.message,
            user_id=request.user_id,
            use_context=request.use_context,
            max_length=request.max_length,
            temperature=request.temperature
        )
        
        return {
            "response": response,
            "user_id": request.user_id,
            "timestamp": datetime.now().isoformat(),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"Ошибка в chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate_code")
async def generate_code_endpoint(
    request: CodeRequest,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для генерации кода"""
    try:
        code = interface.generate_code(request.description, request.language)
        
        return {
            "code": code,
            "language": request.language,
            "timestamp": datetime.now().isoformat(),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"Ошибка в generate_code endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze")
async def analyze_endpoint(
    request: AnalysisRequest,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для анализа текста"""
    try:
        analysis_result = interface.analyze_text(request.text, request.analysis_type)
        
        return {
            "analysis": analysis_result,
            "analysis_type": request.analysis_type,
            "timestamp": datetime.now().isoformat(),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"Ошибка в analyze endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_process")
async def batch_process_endpoint(
    request: BatchRequest,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для пакетной обработки"""
    try:
        results = interface.batch_operation(request.texts, request.operation)
        
        return {
            "results": results,
            "total_processed": len(results),
            "successful_operations": sum(1 for r in results if r['success']),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Ошибка в batch_process endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_endpoint(
    request: TrainingRequest,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для обучения модели"""
    try:
        result = interface.train(
            request.texts,
            epochs=request.epochs,
            batch_size=request.batch_size,
            learning_rate=request.learning_rate
        )
        
        return {
            "training_result": result,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Ошибка в train endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/conversation/{user_id}")
async def get_conversation_history(
    user_id: str,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для получения истории разговора"""
    try:
        history = interface.get_conversation_history(user_id)
        
        if history:
            return {
                "user_id": user_id,
                "history": history,
                "timestamp": datetime.now().isoformat(),
                "success": True
            }
        else:
            return {
                "user_id": user_id,
                "history": None,
                "message": "История не найдена",
                "timestamp": datetime.now().isoformat(),
                "success": False
            }
            
    except Exception as e:
        logger.error(f"Ошибка в get_conversation endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/preferences")
async def update_preferences(
    request: PreferenceUpdate,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для обновления предпочтений пользователя"""
    try:
        interface.update_user_preferences(request.user_id, request.preferences)
        
        return {
            "message": "Предпочтения обновлены",
            "user_id": request.user_id,
            "timestamp": datetime.now().isoformat(),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"Ошибка в update_preferences endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def get_status(interface: UnifiedDeepSeekInterface = Depends(get_interface)):
    """Endpoint для получения статуса системы"""
    try:
        status = interface.get_system_status()
        return {
            "status": status,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Ошибка в status endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/enable_feature/{feature_name}")
async def enable_feature(
    feature_name: str,
    interface: UnifiedDeepSeekInterface = Depends(get_interface)
):
    """Endpoint для включения функции"""
    try:
        success = interface.enable_feature(feature_name)
        
        return {
            "feature": feature_name,
            "enabled": success,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Ошибка в enable_feature endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def create_app():
    """Создание приложения FastAPI"""
    return app

if __name__ == "__main__":
    uvicorn.run(
        "interface.api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )