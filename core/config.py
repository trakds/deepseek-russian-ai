from dataclasses import dataclass
from typing import Optional

@dataclass
class DeepSeekModelConfig:
    """Конфигурация модели DeepSeek"""
    
    vocab_size: int = 50257
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    intermediate_size: int = 11008
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 4096
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-5
    use_cache: bool = True
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    
    # ДОБАВЬТЕ ЭТИ АТРИБУТЫ ДЛЯ СОВМЕСТИМОСТИ С PEFT:
    model_type: str = "deepseek"
    torch_dtype: str = "float32"
    architectures: list = None
    
    def __post_init__(self):
        if self.architectures is None:
            self.architectures = ["DeepSeekForCausalLM"]
    
    def to_dict(self):
        return {key: value for key, value in self.__dict__.items() 
                if not key.startswith('_')}
    
    @classmethod
    def from_dict(cls, config_dict: dict):
        return cls(**config_dict)

@dataclass 
class TrainingConfig:
    """Конфигурация обучения"""
    
    # Data
    batch_size: int = 4
    max_length: int = 512
    train_split: float = 0.9
    
    # Optimization
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    warmup_steps: int = 500
    
    # LoRA
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    
    # Checkpointing
    save_steps: int = 1000
    logging_steps: int = 100
    output_dir: str = "./trained-model"
    
    def to_dict(self):
        return self.__dict__