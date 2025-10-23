from peft import LoraConfig, TaskType

def get_lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.1) -> LoraConfig:
    """Создание конфигурации LoRA"""
    
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[
            "q_proj", "v_proj", "k_proj", "o_proj", 
            "gate_proj", "up_proj", "down_proj"
        ]
    )