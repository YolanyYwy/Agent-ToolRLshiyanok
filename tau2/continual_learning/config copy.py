"""Configuration for GRPO-based continual learning training."""

import os
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


def set_all_seeds(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


@dataclass
class GRPOConfig:
    # Model configuration
    model_name_or_path: str = "/home/houzhiyan/Qwen3-4B"
    model_dtype: str = "bfloat16"
    temperature: float = 0.7
    max_new_tokens: int = 2048

    # User model configuration
    user_model: str = "gpt-4.1"  # 使用 GPT-4.1 API
    use_local_user_model: bool = False  # 默认使用 API
    user_model_temperature: float = 0.0

    # GPT-4.1 API 中转配置
    user_api_base: str = "https://api.lingleap.com/v1"
    user_api_key: str = "sk-xxx"  # 请替换为你的实际 API key

    # Random seed for reproducibility
    seed: int = 42

    # GRPO hyperparameters
    num_samples_per_prompt: int = 4
    kl_coef: float = 0.1
    clip_range: float = 0.2
    gamma: float = 1.0

    # Training configuration
    batch_size_per_gpu: int = 4
    gradient_accumulation_steps: int = 2
    num_steps_per_task: int = 100
    learning_rate: float = 1e-6
    warmup_steps: int = 10
    max_grad_norm: float = 1.0

    # Continual Learning configuration
    cl_algorithm: str = "sequential"
    replay_buffer_size: int = 1000
    replay_ratio: float = 0.2

    # Task configuration
    task_order: list[str] = field(default_factory=lambda: ["airline", "retail", "telecom"])
    max_tasks_per_domain: Optional[int] = None
    train_split: float = 0.8

    # Distributed (env-first)
    world_size: int = field(default_factory=lambda: int(os.environ.get("WORLD_SIZE", "1")))
    local_rank: int = field(default_factory=lambda: int(os.environ.get("LOCAL_RANK", "0")))

    # Logging/checkpointing
    log_dir: str = "logs/grpo_cl"
    save_interval: int = 10
    eval_interval: int = 5
    skip_intermediate_eval: bool = False  # 跳过训练中的中间评估，只在任务结束时评估
    checkpoint_interval: int = 5  # 每隔多少 step 保存一次 checkpoint，用于断点续训
    resume_from_checkpoint: Optional[str] = None  # 从指定 checkpoint 恢复训练
    resume_from_task: int = 0  # 从第几个 task 开始训练（用于持续学习断点续训）
    resume_from_eval_domain: Optional[str] = None  # 从指定 domain 的评估开始恢复（用于评估阶段中断恢复）
    skip_training_for_resume_task: bool = False  # 跳过 resume_from_task 的训练，直接从评估开始

    # API configuration
    user_api_timeout: int = 60  # User API 调用超时时间（秒）
    user_api_max_retries: int = 3  # User API 调用最大重试次数
    verbose: bool = False
    log_interval: int = 10
    use_progress_bar: bool = True
    save_trajectory_logs: bool = True
    trajectory_log_interval: int = 1

    # Evaluation configuration
    pass_at_k: int = 1  # pass@k 中的 k 值
    num_eval_samples: int = 5  # 每个任务评估时生成的样本数
    num_eval_tasks: int = 20  # 评估的任务数量

    # Single-domain baseline checkpoints (for FWT calculation)
    # FWT_j = 顺序训练后性能 - 单任务训练后性能
    single_domain_checkpoint_dir: Optional[str] = None  # 单任务训练的 checkpoint 目录

    # Optimization flags
    use_flash_attention: bool = True
    gradient_checkpointing: bool = True

    # ✅ Weights & Biases
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: Optional[list[str]] = None
    wandb_mode: Optional[str] = None  # online/offline/disabled

    def __post_init__(self):
        valid_dtypes = ["bfloat16", "float16", "float32"]
        if self.model_dtype not in valid_dtypes:
            raise ValueError(f"model_dtype must be one of {valid_dtypes}, got {self.model_dtype}")

        valid_algorithms = [
            "sequential", "replay", "adaptive_replay",
            "ewc", "online_ewc", "ewc_pp",
            "progressive", "dynamic_expansion",
            "fusion", "adaptive_fusion",
        ]
        if self.cl_algorithm not in valid_algorithms:
            raise ValueError(f"cl_algorithm must be one of {valid_algorithms}, got {self.cl_algorithm}")

        valid_domains = ["airline", "retail", "telecom", "delivery", "instore", "ota"]
        for domain in self.task_order:
            if domain not in valid_domains:
                raise ValueError(f"Invalid domain in task_order: {domain}. Must be one of {valid_domains}")

        if self.batch_size_per_gpu < 1:
            raise ValueError(f"batch_size_per_gpu must be >= 1, got {self.batch_size_per_gpu}")

        if self.num_samples_per_prompt < 2:
            raise ValueError(f"num_samples_per_prompt must be >= 2 for GRPO, got {self.num_samples_per_prompt}")

        if not 0.0 < self.train_split < 1.0:
            raise ValueError(f"train_split must be between 0 and 1, got {self.train_split}")

    @property
    def global_batch_size(self) -> int:
        return self.batch_size_per_gpu * self.world_size

    @property
    def effective_batch_size(self) -> int:
        return self.global_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
