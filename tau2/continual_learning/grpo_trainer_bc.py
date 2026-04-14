"""GRPO trainer for continual learning on agent tool-use tasks (Accelerate + wandb)."""

import os
import pickle
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator

from AGentCL.data_model.tasks import Task
from AGentCL.registry import registry

from .config import GRPOConfig, set_all_seeds
from .continual_learning.base import CLAlgorithm, SequentialCL
from .data_loader import TaskDataLoader
from .metrics_tracker import MetricsTracker
from .policy_model import PolicyModel
from .reward_oracle import RewardOracle, Trajectory
from .trajectory_buffer import TrajectoryBuffer
from .trajectory_logger import TrajectoryLogger


class GRPOTrainer:
    def __init__(self, config: GRPOConfig):
        self.config = config

        # Set random seeds for reproducibility
        set_all_seeds(config.seed)

        # Explicitly set CUDA device before creating Accelerator
        # DO NOT modify CUDA_VISIBLE_DEVICES here - let accelerate handle it
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

        if local_rank == 0:
            print(f"[Seed] All random seeds set to {config.seed}")

        # Initialize Accelerator
        # When using DeepSpeed config file, don't specify mixed_precision here
        # as it's already defined in the DeepSpeed config
        use_deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED", "false") == "true"
        if use_deepspeed:
            self.accelerator = Accelerator()
        else:
            mp = "bf16" if config.model_dtype == "bfloat16" else ("fp16" if config.model_dtype == "float16" else "no")
            self.accelerator = Accelerator(mixed_precision=mp)
        self.device = self.accelerator.device

        # sync config with accelerator runtime
        self.config.local_rank = self.accelerator.local_process_index
        self.config.world_size = self.accelerator.num_processes

        self.data_loader = TaskDataLoader(config)
        self.policy = PolicyModel(config, self.device)

        # prepare trainables
        self.policy.model, self.policy.optimizer = self.accelerator.prepare(
            self.policy.model, self.policy.optimizer
        )
        if self.policy.scheduler is not None:
            self.policy.scheduler = self.accelerator.prepare(self.policy.scheduler)

        self.oracle = RewardOracle(evaluation_type="ALL")
        self.trajectory_buffer = TrajectoryBuffer(config)

        # Metrics tracker only on main process
        if self.is_main_process():
            self.metrics = MetricsTracker(config)
            # ✅ init wandb here
            self.metrics.init_wandb()
        else:
            self.metrics = None

        # Trajectory logger only on main process
        if self.is_main_process():
            trajectory_log_dir = Path(config.log_dir) / "trajectory_logs"
            self.trajectory_logger = TrajectoryLogger(
                log_dir=str(trajectory_log_dir),
                enabled=config.save_trajectory_logs,
            )
        else:
            self.trajectory_logger = None

        self.cl_algorithm = self._create_cl_algorithm()

        # 从 checkpoint 恢复模型（如果指定）
        resume_checkpoint = getattr(config, 'resume_from_checkpoint', None)
        if resume_checkpoint:
            self._load_step_checkpoint(resume_checkpoint)

        if self.is_main_process():
            print(f"[Accelerate] world_size={self.config.world_size} local_rank={self.config.local_rank}")

    def is_main_process(self) -> bool:
        return self.accelerator.is_main_process

    def _create_cl_algorithm(self) -> CLAlgorithm:
        if self.config.cl_algorithm == "sequential":
            return SequentialCL()
        elif self.config.cl_algorithm == "replay":
            from .continual_learning.replay import ReplayCL
            return ReplayCL(
                replay_ratio=self.config.replay_ratio,
                replay_strategy="random",
                min_buffer_size=10,
                replay_all_domains=True,
            )
        elif self.config.cl_algorithm == "adaptive_replay":
            from .continual_learning.replay import AdaptiveReplayCL
            return AdaptiveReplayCL(
                initial_replay_ratio=self.config.replay_ratio,
                max_replay_ratio=0.5,
                min_replay_ratio=0.1,
                adaptation_rate=0.1,
                forgetting_threshold=0.1,
                replay_strategy="random",
            )
        elif self.config.cl_algorithm == "ewc":
            from .continual_learning.ewc import EWCCL
            return EWCCL(ewc_lambda=0.4, fisher_sample_size=200, online_ewc=False)
        elif self.config.cl_algorithm == "online_ewc":
            from .continual_learning.ewc import OnlineEWCCL
            return OnlineEWCCL(ewc_lambda=0.4, fisher_sample_size=200, gamma=0.9)
        elif self.config.cl_algorithm == "ewc_pp":
            from .continual_learning.ewc import EWCPPCL
            return EWCPPCL(ewc_lambda=0.4, fisher_sample_size=200, num_samples_per_input=5)
        elif self.config.cl_algorithm == "progressive":
            from .continual_learning.progressive import ProgressiveNetsCL
            return ProgressiveNetsCL(adapter_size=256, use_lateral_connections=True, freeze_previous_columns=True)
        elif self.config.cl_algorithm == "dynamic_expansion":
            from .continual_learning.progressive import DynamicExpansionCL
            return DynamicExpansionCL(base_adapter_size=256, min_adapter_size=128, max_adapter_size=512)
        elif self.config.cl_algorithm == "fusion":
            from .continual_learning.fusion import ModelFusionCL
            return ModelFusionCL(fusion_strategy="weighted_average", merge_frequency="per_task", keep_task_models=True)
        elif self.config.cl_algorithm == "adaptive_fusion":
            from .continual_learning.fusion import AdaptiveFusionCL
            return AdaptiveFusionCL(fusion_strategy="weighted_average", num_weight_search_steps=10)
        else:
            raise ValueError(f"Unknown CL algorithm: {self.config.cl_algorithm}")

    def train(self):
        """
        完整的持续学习训练流程，包含：
        - Zero-shot 基准测试（随机初始化模型在所有 domain 上的性能）
        - 单任务 baseline 评估（加载预训练的单任务模型，用于 FWT 计算）
        - 持续学习训练
        - FWT (Forward Transfer): 顺序训练完任务 1~j 后在任务 j 上的性能 - 只在任务 j 上单独训练后的性能
        - BWT (Backward Transfer): 训练完任务 i 后在任务 j 上的性能 - 刚训练完任务 j 时的性能 (i > j)
          形成一个下三角矩阵，每训完一个 domain 都测试之前所有 domain
        - AP (Average Performance): 训练完任务 t 后，在所有已见任务上的平均性能
        - AIP (Average Incremental Performance): 所有 AP_t 的平均值
        - Generalization: 最后一个 domain 不参与训练，比较训练后 vs 未训练模型
        """
        # 最后一个 domain 用于泛化测试，不参与训练
        train_domains = self.config.task_order[:-1] if len(self.config.task_order) > 1 else self.config.task_order
        generalization_domain = self.config.task_order[-1] if len(self.config.task_order) > 1 else None
        num_train_tasks = len(train_domains)

        if self.is_main_process():
            print(f"\n{'='*60}")
            print(f"[Setup] Training domains: {train_domains}")
            print(f"[Setup] Generalization test domain: {generalization_domain}")
            print(f"{'='*60}\n")

        # ========== Phase 1: Zero-shot 基准测试 ==========
        zero_shot_performance = {}  # zero_shot_performance[domain] = score

        if self.is_main_process():
            print(f"\n{'='*60}")
            print(f"[Phase 1] Zero-shot evaluation (before any training)")
            print(f"{'='*60}")

        # 所有 rank 都参与评估
        for domain in train_domains:
            if self.is_main_process():
                print(f"\n[Zero-shot] Testing {domain}...")
            results = self.evaluate_task_pass_at_k_distributed(domain)
            if self.is_main_process():
                zero_shot_performance[domain] = results.get('pass_at_k_mean', 0)
                self.metrics.log_generalization(f"zero_shot_{domain}", results)
                print(f"[Zero-shot] {domain}: pass@{self.config.pass_at_k}_mean = {zero_shot_performance[domain]:.3f}")

        if generalization_domain:
            if self.is_main_process():
                print(f"\n[Zero-shot] Testing {generalization_domain} (generalization domain)...")
            results = self.evaluate_task_pass_at_k_distributed(generalization_domain)
            if self.is_main_process():
                zero_shot_performance[generalization_domain] = results.get('pass_at_k_mean', 0)
                self.metrics.log_generalization(f"zero_shot_{generalization_domain}", results)
                print(f"[Zero-shot] {generalization_domain}: pass@{self.config.pass_at_k}_mean = {zero_shot_performance[generalization_domain]:.3f}")

        if self.is_main_process():
            print(f"\n[Zero-shot Summary]")
            for domain, score in zero_shot_performance.items():
                print(f"  {domain}: {score:.3f}")

        self.accelerator.wait_for_everyone()

        # ========== Phase 1.5: 单任务 Baseline 评估（用于 FWT 计算）==========
        # FWT_j = 顺序训练后性能 - 单任务训练后性能
        single_task_performance = {}  # single_task_performance[domain] = score

        if self.config.single_domain_checkpoint_dir:
            if self.is_main_process():
                print(f"\n{'='*60}")
                print(f"[Phase 1.5] Single-task baseline evaluation (for FWT)")
                print(f"[Phase 1.5] Loading from: {self.config.single_domain_checkpoint_dir}")
                print(f"{'='*60}")

            single_ckpt_dir = Path(self.config.single_domain_checkpoint_dir)
            for domain in train_domains:
                domain_ckpt = single_ckpt_dir / domain / "model"
                if domain_ckpt.exists():
                    if self.is_main_process():
                        print(f"\n[Single-task] Loading {domain} checkpoint...")
                    # 保存当前模型状态
                    current_state = {k: v.clone() for k, v in self.policy.model.state_dict().items()}
                    # 加载单任务模型（所有 rank 都需要加载）
                    self.policy.load_checkpoint(str(domain_ckpt))
                    self.accelerator.wait_for_everyone()
                    # 评估（所有 rank 参与）
                    results = self.evaluate_task_pass_at_k_distributed(domain)
                    if self.is_main_process():
                        single_task_performance[domain] = results.get('pass_at_k_mean', 0)
                        self.metrics.log_generalization(f"single_task_{domain}", results)
                        print(f"[Single-task] {domain}: pass@{self.config.pass_at_k}_mean = {single_task_performance[domain]:.3f}")
                    # 恢复当前模型状态（所有 rank 都需要恢复）
                    self.policy.model.load_state_dict(current_state)
                    self.accelerator.wait_for_everyone()
                else:
                    if self.is_main_process():
                        print(f"[Single-task] Warning: No checkpoint for {domain}, using zero-shot as baseline")
                        single_task_performance[domain] = zero_shot_performance.get(domain, 0)

            if self.is_main_process():
                print(f"\n[Single-task Summary]")
                for domain, score in single_task_performance.items():
                    print(f"  {domain}: {score:.3f}")
        else:
            if self.is_main_process():
                print(f"\n[Phase 1.5] No single_domain_checkpoint_dir specified, using zero-shot as FWT baseline")
                single_task_performance = zero_shot_performance.copy()

        self.accelerator.wait_for_everyone()

        # ========== Phase 2: 持续学习训练 ==========
        # performance_matrix[i][j] = 训练完任务 i 后在任务 j 上的性能
        # 用于计算 FWT, BWT, AP
        performance_matrix = {}  # performance_matrix[task_idx] = {domain: score}
        ap_list = []  # 记录每个阶段的 AP
        bwt_matrix = {}  # bwt_matrix[i][j] = BWT_{i,j} (i > j)

        # 支持从指定 task 开始训练（断点续训）
        start_task_idx = getattr(self.config, 'resume_from_task', 0)
        if start_task_idx > 0 and self.is_main_process():
            print(f"\n[Resume] Starting from task {start_task_idx} ({train_domains[start_task_idx]})")

        for task_idx, domain in enumerate(train_domains):
            # 跳过已完成的 task
            if task_idx < start_task_idx:
                if self.is_main_process():
                    print(f"\n[Skip] Task {task_idx} ({domain}) - already completed")
                continue

            if self.is_main_process():
                print(f"\n{'='*60}")
                print(f"[Phase 2] Task {task_idx}: Training on {domain}")
                print(f"{'='*60}")
                self.metrics.start_task_progress(task_idx, domain)

            # 训练当前任务
            self.train_task(domain, task_idx)

            if self.is_main_process():
                self.metrics.close_task_progress()

            # ========== 评估阶段（所有 rank 必须参与）==========
            # 在 DeepSpeed ZeRO 模式下，generate_responses 需要所有 rank 参与
            # 因此评估不能只在 main process 执行
            self.accelerator.wait_for_everyone()

            if self.is_main_process():
                print(f"\n[Evaluation after Task {task_idx}] Testing all trained domains (0~{task_idx})...")
                performance_matrix[task_idx] = {}

            # 评估所有已训练的 domain
            for eval_idx in range(task_idx + 1):
                eval_domain = train_domains[eval_idx]
                if self.is_main_process():
                    print(f"\n[Eval] Testing {eval_domain}...")

                # 所有 rank 都参与评估（内部会调用 generate_responses）
                results = self.evaluate_task_pass_at_k_distributed(eval_domain)

                if self.is_main_process():
                    score = results.get('pass_at_k_mean', 0)
                    performance_matrix[task_idx][eval_domain] = score
                    print(f"[Eval] {eval_domain}: pass@{self.config.pass_at_k}_mean = {score:.3f}")

            # 同步确保所有评估完成
            self.accelerator.wait_for_everyone()

            if self.is_main_process():
                # 计算当前阶段的 AP (Average Performance)
                ap_t = sum(performance_matrix[task_idx].values()) / (task_idx + 1)
                ap_list.append(ap_t)

                # 计算当前任务的 FWT（使用单任务 baseline）
                # FWT_j = 顺序训练后性能 - 单任务训练后性能
                baseline = single_task_performance.get(domain, zero_shot_performance.get(domain, 0))
                fwt_j = performance_matrix[task_idx][domain] - baseline

                # 计算 BWT 矩阵：对于之前的每个任务 j < task_idx
                # BWT_{task_idx, j} = R_{task_idx, j} - R_{j, j}
                bwt_matrix[task_idx] = {}
                for prev_idx in range(task_idx):
                    prev_domain = train_domains[prev_idx]
                    current_perf = performance_matrix[task_idx][prev_domain]
                    after_train_perf = performance_matrix[prev_idx][prev_domain]
                    bwt_ij = current_perf - after_train_perf
                    bwt_matrix[task_idx][prev_domain] = bwt_ij

                print(f"\n[Metrics after Task {task_idx}]")
                print(f"  AP_{task_idx} (Average Performance): {ap_t:.3f}")
                print(f"  FWT_{task_idx} ({domain}): {fwt_j:+.3f}")
                print(f"    - After CL training: {performance_matrix[task_idx][domain]:.3f}")
                print(f"    - Single-task baseline: {baseline:.3f}")

                # 打印 BWT 矩阵当前行
                if task_idx > 0:
                    print(f"  BWT after Task {task_idx}:")
                    for prev_idx in range(task_idx):
                        prev_domain = train_domains[prev_idx]
                        bwt_val = bwt_matrix[task_idx][prev_domain]
                        print(f"    BWT_{task_idx},{prev_idx} ({prev_domain}): {bwt_val:+.3f}")

                # 记录到 metrics
                transfer_metrics = {
                    "AP": ap_t,
                    f"FWT_{domain}": fwt_j,
                    "current_task": domain,
                    "num_tasks_seen": task_idx + 1,
                }
                # 添加 BWT 值
                for prev_domain, bwt_val in bwt_matrix.get(task_idx, {}).items():
                    transfer_metrics[f"BWT_{task_idx}_{prev_domain}"] = bwt_val
                self.metrics.log_transfer(task_idx, transfer_metrics)

            # 所有 rank 必须在 checkpoint 保存前同步
            if self.is_main_process():
                print(f"\n[Sync] Waiting for all ranks before checkpoint...")
            self.accelerator.wait_for_everyone()
            if self.is_main_process():
                print(f"[Sync] All ranks synchronized. Saving checkpoint...")

            # 所有 rank 都需要调用 save_checkpoint 来保存各自的 optimizer state
            self.save_checkpoint(task_idx)
            if self.is_main_process():
                print(f"[Checkpoint] Task {task_idx} checkpoint saved.")

            # 所有 rank 必须在 post_task_hook 前同步
            if self.is_main_process():
                print(f"[Sync] Waiting for all ranks before post_task_hook...")
            self.accelerator.wait_for_everyone()
            if self.is_main_process():
                print(f"[Sync] All ranks synchronized. Running post_task_hook...")

            # 传递已经计算好的 performance，避免重复评估
            current_performance = None
            if self.is_main_process() and task_idx in performance_matrix:
                current_performance = performance_matrix[task_idx].get(domain, None)

            self.cl_algorithm.post_task_hook(self, domain, performance=current_performance)

            if self.is_main_process():
                print(f"[Task {task_idx}] Completed.\n")

        # ========== Phase 3: 最终评估与指标计算 ==========
        if self.is_main_process():
            print(f"\n{'='*60}")
            print(f"[Phase 3] Final evaluation and metrics computation")
            print(f"{'='*60}")

        # 3.1 最终性能评估（所有训练 domain）- 所有 rank 参与
        final_performance = {}
        if self.is_main_process():
            print(f"\n[Final Evaluation] Testing all trained domains...")

        for domain in train_domains:
            if self.is_main_process():
                print(f"\n[Final] Testing {domain}...")
            results = self.evaluate_task_pass_at_k_distributed(domain)
            if self.is_main_process():
                final_performance[domain] = results.get('pass_at_k_mean', 0)
                self.metrics.log_generalization(f"final_{domain}", results)
                print(f"[Final] {domain}: pass@{self.config.pass_at_k}_mean = {final_performance[domain]:.3f}")

        # 3.2 泛化性测试 - 所有 rank 参与
        final_generalization = 0
        if generalization_domain:
            if self.is_main_process():
                print(f"\n[Generalization] Testing {generalization_domain} (unseen domain)...")
            results = self.evaluate_task_pass_at_k_distributed(generalization_domain)
            if self.is_main_process():
                final_generalization = results.get('pass_at_k_mean', 0)
                self.metrics.log_generalization(f"final_{generalization_domain}", results)
                print(f"[Generalization] {generalization_domain}: pass@{self.config.pass_at_k}_mean = {final_generalization:.3f}")

        self.accelerator.wait_for_everyone()

        if self.is_main_process():
            # ========== 计算所有 CL 指标 ==========
            print(f"\n{'='*60}")
            print(f"[Final CL Metrics Summary]")
            print(f"{'='*60}")

            # FWT (Forward Transfer) for each task
            # FWT_j = 顺序训练后性能 - 单任务训练后性能
            print(f"\n[FWT] Forward Transfer (顺序训练后性能 - 单任务训练后性能):")
            fwt_values = []
            for task_idx, domain in enumerate(train_domains):
                baseline = single_task_performance.get(domain, zero_shot_performance.get(domain, 0))
                fwt_j = performance_matrix[task_idx][domain] - baseline
                fwt_values.append(fwt_j)
                print(f"  FWT_{task_idx} ({domain}): {fwt_j:+.3f} = {performance_matrix[task_idx][domain]:.3f} - {baseline:.3f}")
            avg_fwt = sum(fwt_values) / len(fwt_values) if fwt_values else 0
            print(f"  Average FWT: {avg_fwt:+.3f}")

            # BWT Matrix (Backward Transfer)
            # 打印完整的 BWT 矩阵
            print(f"\n[BWT Matrix] Backward Transfer Matrix:")
            print(f"  BWT_{{i,j}} = R_{{i,j}} - R_{{j,j}} (训练完任务i后在任务j上的性能 - 刚训练完任务j时的性能)")

            # 收集所有 BWT 值用于计算平均
            all_bwt_values = []

            # 打印矩阵头
            header = "After\\On  " + "  ".join([f"{d[:6]:>8}" for d in train_domains])
            print(f"  {header}")
            print(f"  {'-' * len(header)}")

            for i in range(len(train_domains)):
                row = f"  Task {i:<3} "
                for j in range(len(train_domains)):
                    if j < i:
                        # BWT_{i,j} = R_{i,j} - R_{j,j}
                        bwt_val = bwt_matrix.get(i, {}).get(train_domains[j], 0)
                        all_bwt_values.append(bwt_val)
                        row += f"{bwt_val:+8.3f}  "
                    elif j == i:
                        row += f"{'---':>8}  "
                    else:
                        row += f"{'':>8}  "
                print(row)

            avg_bwt = sum(all_bwt_values) / len(all_bwt_values) if all_bwt_values else 0
            print(f"\n  Average BWT (from matrix): {avg_bwt:+.3f}")
            if avg_bwt < 0:
                print(f"  (Negative BWT indicates forgetting)")

            # 最终 BWT（训练完所有任务后）
            print(f"\n[Final BWT] After all training:")
            final_bwt_values = []
            for task_idx, domain in enumerate(train_domains[:-1]):  # 除了最后一个任务
                final_score = final_performance[domain]
                after_training_score = performance_matrix[task_idx][domain]
                bwt_j = final_score - after_training_score
                final_bwt_values.append(bwt_j)
                print(f"  BWT_final_{task_idx} ({domain}): {bwt_j:+.3f} = {final_score:.3f} - {after_training_score:.3f}")
            avg_final_bwt = sum(final_bwt_values) / len(final_bwt_values) if final_bwt_values else 0
            print(f"  Average Final BWT: {avg_final_bwt:+.3f}")

            # AP (Average Performance) at each stage
            print(f"\n[AP] Average Performance at each stage:")
            for task_idx, ap in enumerate(ap_list):
                print(f"  AP_{task_idx}: {ap:.3f}")

            # AIP (Average Incremental Performance)
            aip = sum(ap_list) / len(ap_list) if ap_list else 0
            print(f"\n[AIP] Average Incremental Performance: {aip:.3f}")

            # Final Average Performance
            final_ap = sum(final_performance.values()) / len(final_performance) if final_performance else 0
            print(f"\n[Final AP] Final Average Performance: {final_ap:.3f}")

            # Generalization
            if generalization_domain:
                gen_improvement = final_generalization - zero_shot_performance.get(generalization_domain, 0)
                print(f"\n[Generalization] Domain: {generalization_domain}")
                print(f"  Zero-shot: {zero_shot_performance.get(generalization_domain, 0):.3f}")
                print(f"  After training: {final_generalization:.3f}")
                print(f"  Improvement: {gen_improvement:+.3f}")

            # 汇总表格
            print(f"\n{'='*80}")
            print(f"[Summary Table]")
            print(f"{'='*80}")
            print(f"{'Domain':<12} {'Zero-shot':<10} {'Single':<10} {'After CL':<10} {'Final':<10} {'FWT':<10} {'Final BWT':<10}")
            print(f"{'-'*80}")
            for task_idx, domain in enumerate(train_domains):
                zs = zero_shot_performance.get(domain, 0)
                st = single_task_performance.get(domain, zs)
                at = performance_matrix[task_idx][domain]
                fn = final_performance[domain]
                fwt = at - st  # FWT = 顺序训练后 - 单任务训练后
                bwt = fn - at  # Final BWT
                print(f"{domain:<12} {zs:<10.3f} {st:<10.3f} {at:<10.3f} {fn:<10.3f} {fwt:<+10.3f} {bwt:<+10.3f}")
            if generalization_domain:
                zs = zero_shot_performance.get(generalization_domain, 0)
                fn = final_generalization
                print(f"{generalization_domain:<12} {zs:<10.3f} {'N/A':<10} {'N/A':<10} {fn:<10.3f} {'N/A':<10} {'N/A':<10}")
            print(f"{'-'*80}")
            print(f"{'Average':<12} {'':<10} {'':<10} {'':<10} {final_ap:<10.3f} {avg_fwt:<+10.3f} {avg_final_bwt:<+10.3f}")
            print(f"{'AIP':<12} {aip:<10.3f}")
            print(f"{'Avg BWT(M)':<12} {avg_bwt:<+10.3f}  (from BWT matrix)")
            print(f"{'='*80}")

            # 保存最终指标
            final_metrics = {
                "avg_fwt": avg_fwt,
                "avg_bwt_matrix": avg_bwt,  # BWT 矩阵的平均值
                "avg_bwt_final": avg_final_bwt,  # 最终 BWT
                "aip": aip,
                "final_ap": final_ap,
                "bwt_matrix": bwt_matrix,  # 保存完整的 BWT 矩阵
                "performance_matrix": performance_matrix,  # 保存完整的性能矩阵
                "single_task_performance": single_task_performance,  # 单任务 baseline
            }
            if generalization_domain:
                final_metrics["generalization"] = gen_improvement
            self.metrics.log_transfer(-1, final_metrics)  # -1 表示最终指标

        if self.is_main_process():
            self.metrics.save()
            self.metrics.close()

    def train_task(self, domain: str, task_idx: int):
        train_tasks = self.data_loader.get_train_tasks(domain)

        # 检查是否需要从 checkpoint 恢复
        start_step = 0
        resume_checkpoint = getattr(self.config, 'resume_from_checkpoint', None)
        if resume_checkpoint:
            # 从 checkpoint 路径解析 step 信息
            import re
            match = re.search(r'step_(\d+)', resume_checkpoint)
            if match:
                start_step = int(match.group(1)) + 1  # 从下一个 step 开始
                if self.is_main_process():
                    print(f"[Resume] Resuming from step {start_step}")
                # 只在第一次使用后清除，避免重复加载
                self.config.resume_from_checkpoint = None

        for step in range(start_step, self.config.num_steps_per_task):
            batch = self._sample_batch(train_tasks, domain)
            metrics = self.train_step(batch, domain, step)

            if self.is_main_process() and metrics:
                self.metrics.log_step(task_idx, step, metrics)

            # 定期保存 checkpoint，用于断点续训
            checkpoint_interval = getattr(self.config, 'checkpoint_interval', 5)
            if checkpoint_interval > 0 and (step + 1) % checkpoint_interval == 0:
                self.accelerator.wait_for_everyone()
                if self.is_main_process():
                    self._save_step_checkpoint(task_idx, domain, step)
                self.accelerator.wait_for_everyone()

            # 评估阶段：只在多 domain 训练时进行中间评估，单 domain 跳过
            # 通过 skip_intermediate_eval 配置控制
            skip_eval = getattr(self.config, 'skip_intermediate_eval', False)
            if not skip_eval and step % self.config.eval_interval == 0 and step > 0:
                if self.is_main_process():
                    print(f"\n{'='*50}")
                    print(f"[Step {step}] Entering evaluation phase...")
                    print(f"{'='*50}")
                    eval_metrics = self.evaluate_task(domain)
                    self.metrics.log_eval(task_idx, step, eval_metrics)
                    print(f"{'='*50}")
                    print(f"[Step {step}] Evaluation completed. Metrics: reward_mean={eval_metrics.get('reward_mean', 0):.3f}, pass_rate={eval_metrics.get('pass_rate', 0):.1%}")
                    print(f"{'='*50}\n")
                # 关键：所有 rank 在评估后同步，避免死锁
                if self.is_main_process():
                    print(f"[Sync] Waiting for all ranks to synchronize...")
                self.accelerator.wait_for_everyone()
                if self.is_main_process():
                    print(f"[Sync] All ranks synchronized. Continuing to step {step + 1}...\n")

    def _save_step_checkpoint(self, task_idx: int, domain: str, step: int):
        """保存训练中间 checkpoint，用于断点续训。所有 rank 都需要调用。"""
        ckpt_dir = Path(self.config.log_dir) / f"checkpoint_task_{task_idx}_step_{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if self.is_main_process():
            print(f"[Checkpoint] Saving step checkpoint to {ckpt_dir}...")

        # 所有 rank 都保存模型和 optimizer state
        unwrapped = self.accelerator.unwrap_model(self.policy.model)
        self.policy.save_checkpoint(str(ckpt_dir / "model"), model_override=unwrapped)

        # 只有 main process 保存其他文件
        if self.is_main_process():
            import json
            state = {
                "task_idx": task_idx,
                "domain": domain,
                "step": step,
                "config": self.config.to_dict(),
            }
            with open(ckpt_dir / "training_state.json", "w") as f:
                json.dump(state, f, indent=2)

            # 保存 trajectory buffer
            self.trajectory_buffer.save(str(ckpt_dir / "trajectories.json"))

            # 保存 metrics
            self.metrics.save()

        print(f"[Checkpoint] Step {step} checkpoint saved.")

        # 清理旧的 step checkpoint，只保留最近 2 个
        self._cleanup_old_step_checkpoints(task_idx, keep_last=2)

    def _cleanup_old_step_checkpoints(self, task_idx: int, keep_last: int = 2):
        """清理旧的 step checkpoint，只保留最近几个"""
        import shutil
        log_dir = Path(self.config.log_dir)

        # 找到所有 step checkpoint
        pattern = f"checkpoint_task_{task_idx}_step_*"
        checkpoints = sorted(log_dir.glob(pattern), key=lambda p: int(p.name.split("_")[-1]))

        # 删除旧的，只保留最近的
        if len(checkpoints) > keep_last:
            for old_ckpt in checkpoints[:-keep_last]:
                try:
                    shutil.rmtree(old_ckpt)
                    print(f"[Checkpoint] Removed old checkpoint: {old_ckpt.name}")
                except Exception as e:
                    print(f"[Checkpoint] Failed to remove {old_ckpt.name}: {e}")

    def _load_step_checkpoint(self, checkpoint_dir: str):
        """从 step checkpoint 恢复训练状态"""
        import json
        ckpt_path = Path(checkpoint_dir)

        if not ckpt_path.exists():
            if self.is_main_process():
                print(f"[Resume] Checkpoint not found: {checkpoint_dir}")
            return

        if self.is_main_process():
            print(f"\n{'='*60}")
            print(f"[Resume] Loading checkpoint from {checkpoint_dir}")
            print(f"{'='*60}")

        # 加载模型
        model_path = ckpt_path / "model"
        if model_path.exists():
            self.policy.load_checkpoint(str(model_path))
            if self.is_main_process():
                print(f"[Resume] Model loaded from {model_path}")

        # 加载训练状态
        state_path = ckpt_path / "training_state.json"
        if state_path.exists():
            with open(state_path, "r") as f:
                state = json.load(f)
            if self.is_main_process():
                print(f"[Resume] Training state: task_idx={state.get('task_idx')}, "
                      f"domain={state.get('domain')}, step={state.get('step')}")

        # 加载 trajectory buffer
        traj_path = ckpt_path / "trajectories.json"
        if traj_path.exists():
            self.trajectory_buffer.load(str(traj_path))
            if self.is_main_process():
                print(f"[Resume] Trajectory buffer loaded")

        # 同步所有 rank
        self.accelerator.wait_for_everyone()

        if self.is_main_process():
            print(f"[Resume] Checkpoint loaded successfully")
            print(f"{'='*60}\n")

    def _sync_forward_count(self, local_count: int) -> int:
        """
        Synchronize the number of forward passes across all ranks.
        Returns the maximum count so all ranks can execute the same number of forwards.
        """
        if self.config.world_size == 1:
            return local_count

        count_tensor = torch.tensor([local_count], dtype=torch.long, device=self.device)
        dist.all_reduce(count_tensor, op=dist.ReduceOp.MAX)
        return count_tensor.item()

    def _gather_rewards_across_ranks(self, local_rewards: List[float]) -> Tuple[List[float], bool, bool]:
        """
        Gather rewards from all ranks to determine if we have both positive and negative samples.

        Returns:
            all_rewards: List of all rewards across all ranks
            has_positive: Whether there's at least one positive sample (reward > 0)
            has_negative: Whether there's at least one negative sample (reward <= 0)
        """
        world_size = self.config.world_size

        if world_size == 1:
            # Single GPU mode - no need to gather
            has_positive = any(r > 0 for r in local_rewards)
            has_negative = any(r <= 0 for r in local_rewards)
            return local_rewards, has_positive, has_negative

        # Multi-GPU: gather rewards across all ranks
        # First, gather the count of rewards from each rank
        local_count = torch.tensor([len(local_rewards)], dtype=torch.long, device=self.device)
        all_counts = [torch.zeros(1, dtype=torch.long, device=self.device) for _ in range(world_size)]
        dist.all_gather(all_counts, local_count)
        all_counts = [c.item() for c in all_counts]

        # Pad local rewards to max count for gathering
        max_count = max(all_counts) if all_counts else 0
        if max_count == 0:
            return [], False, False

        # Pad with -999 (sentinel value) for empty slots
        padded_rewards = local_rewards + [-999.0] * (max_count - len(local_rewards))
        local_tensor = torch.tensor(padded_rewards, dtype=torch.float32, device=self.device)

        # Gather all rewards
        all_tensors = [torch.zeros(max_count, dtype=torch.float32, device=self.device) for _ in range(world_size)]
        dist.all_gather(all_tensors, local_tensor)

        # Flatten and filter out sentinel values
        all_rewards = []
        for rank_idx, (tensor, count) in enumerate(zip(all_tensors, all_counts)):
            all_rewards.extend(tensor[:count].tolist())

        has_positive = any(r > 0 for r in all_rewards)
        has_negative = any(r <= 0 for r in all_rewards)

        return all_rewards, has_positive, has_negative

    def _sync_skip_decision(self, should_skip: bool) -> bool:
        """
        Synchronize skip decision across all ranks.
        All ranks must agree to skip or not skip to avoid deadlock.
        """
        if self.config.world_size == 1:
            return should_skip

        # Convert to tensor and all_reduce with MAX
        # If any rank says don't skip (0), result will reflect that
        skip_tensor = torch.tensor([1 if should_skip else 0], dtype=torch.long, device=self.device)
        dist.all_reduce(skip_tensor, op=dist.ReduceOp.MIN)  # All must agree to skip

        return skip_tensor.item() == 1

    def train_step(self, batch: list[Task], domain: str, step: int = 0) -> Optional[dict]:
        self.policy.model.train()

        step_metrics = defaultdict(list)
        accum_steps = self.config.gradient_accumulation_steps
        micro_count = 0

        for task_idx, task in enumerate(batch):
            env = self._create_environment(domain)

            if self.is_main_process():
                print(f"\n[Step {step}] Task {task_idx+1}/{len(batch)}: {task.id}")

            # ========== Phase 1: Generate trajectories (each rank independently) ==========
            try:
                trajectories = self.policy.generate_responses(
                    task=task,
                    environment=env,
                    num_samples=self.config.num_samples_per_prompt,
                    domain=domain,
                )
            except Exception as e:
                if self.is_main_process():
                    print(f"  ✗ Failed to generate trajectories: {e}")
                trajectories = []

            # ========== Phase 2: Compute rewards locally ==========
            local_rewards = []
            local_reward_infos = []

            if trajectories:
                local_reward_infos = self.oracle.compute_batch_rewards_with_info(
                    task=task,
                    trajectories=trajectories,
                    domain=domain,
                    solo_mode=False,
                )
                local_rewards = [ri.reward for ri in local_reward_infos]

            # ========== Phase 3: Gather rewards across all ranks ==========
            all_rewards, has_positive, has_negative = self._gather_rewards_across_ranks(local_rewards)

            # ========== Phase 4: Decide whether to skip this task ==========
            # Skip if: no samples, or all positive, or all negative
            local_should_skip = (
                len(all_rewards) == 0 or
                not has_positive or
                not has_negative
            )

            # Synchronize skip decision across all ranks
            should_skip = self._sync_skip_decision(local_should_skip)

            if should_skip:
                skip_reason = "no samples"
                if len(all_rewards) > 0:
                    if not has_positive:
                        skip_reason = "all negative (no learning signal)"
                    elif not has_negative:
                        skip_reason = "all positive (no contrast)"

                if self.is_main_process():
                    # Print global stats
                    print(f"  Global stats: total={len(all_rewards)}, "
                          f"pos={sum(1 for r in all_rewards if r > 0)}, "
                          f"neg={sum(1 for r in all_rewards if r <= 0)}")

                    # Print all local samples even when skipping
                    for sample_idx, (traj, reward, reward_info) in enumerate(zip(trajectories, local_rewards, local_reward_infos)):
                        term_reason = traj.termination_reason
                        if hasattr(term_reason, 'value'):
                            term_reason = term_reason.value

                        status = "✓" if reward > 0.5 else "✗"
                        print(f"  [{status}] Sample {sample_idx+1}: reward={reward:.3f}, "
                              f"termination={term_reason}, messages={len(traj.messages)}")

                        # Print reward breakdown if available
                        if reward_info.info:
                            info = reward_info.info
                            if "completion_details" in info:
                                details = info["completion_details"]
                                print(f"      H1={details.get('h1_score', 0):.2f}, "
                                      f"H2={details.get('h2_score', 0):.2f}, "
                                      f"H3={details.get('h3_score', 0):.2f}")

                    # Print skip reason and all rewards
                    print(f"  ⏭ Skipping task update: {skip_reason}")
                    print(f"    All rewards across ranks: {all_rewards}")

                # Log trajectories even if skipping (for analysis)
                for sample_idx, (traj, reward, reward_info) in enumerate(zip(trajectories, local_rewards, local_reward_infos)):
                    self.trajectory_buffer.add(domain=domain, task=task, trajectory=traj, reward=reward)
                    if (
                        self.is_main_process()
                        and self.trajectory_logger
                        and step % self.config.trajectory_log_interval == 0
                    ):
                        self.trajectory_logger.log_trajectory(
                            task=task,
                            trajectory=traj,
                            reward=reward,
                            domain=domain,
                            step=step,
                            sample_idx=sample_idx,
                            reward_info=reward_info,
                        )
                continue

            # ========== Phase 5: Compute advantages using global mean ==========
            global_mean_reward = float(np.mean(all_rewards))

            # Each rank computes advantages for its own trajectories using global mean
            advantages = torch.tensor(
                [r - global_mean_reward for r in local_rewards],
                dtype=torch.float32,
                device=self.device
            )

            # Print trajectory results
            if self.is_main_process():
                print(f"  Global stats: mean={global_mean_reward:.3f}, "
                      f"pos={sum(1 for r in all_rewards if r > 0)}, "
                      f"neg={sum(1 for r in all_rewards if r <= 0)}, "
                      f"total={len(all_rewards)}")

                for sample_idx, (traj, reward, reward_info) in enumerate(zip(trajectories, local_rewards, local_reward_infos)):
                    term_reason = traj.termination_reason
                    if hasattr(term_reason, 'value'):
                        term_reason = term_reason.value

                    status = "✓" if reward > 0.5 else "✗"
                    adv = reward - global_mean_reward
                    print(f"  [{status}] Sample {sample_idx+1}: reward={reward:.3f}, "
                          f"adv={adv:+.3f}, termination={term_reason}, messages={len(traj.messages)}")

                    # Print reward breakdown if available
                    if reward_info.info:
                        info = reward_info.info
                        if "completion_details" in info:
                            details = info["completion_details"]
                            print(f"      H1={details.get('h1_score', 0):.2f}, "
                                  f"H2={details.get('h2_score', 0):.2f}, "
                                  f"H3={details.get('h3_score', 0):.2f}")

            # Log trajectories
            for sample_idx, (traj, reward, reward_info) in enumerate(zip(trajectories, local_rewards, local_reward_infos)):
                self.trajectory_buffer.add(domain=domain, task=task, trajectory=traj, reward=reward)
                if (
                    self.is_main_process()
                    and self.trajectory_logger
                    and step % self.config.trajectory_log_interval == 0
                ):
                    self.trajectory_logger.log_trajectory(
                        task=task,
                        trajectory=traj,
                        reward=reward,
                        domain=domain,
                        step=step,
                        sample_idx=sample_idx,
                        reward_info=reward_info,
                    )

            # ========== Phase 6: Compute loss and backward ==========
            self.policy.model.train()

            # Debug: print from all ranks
            rank = self.config.local_rank

            # 计算本地需要的 forward 次数，然后同步
            local_forwards = self.policy.count_forwards_needed(trajectories)
            synced_forwards = self._sync_forward_count(local_forwards)
            print(f"  [Rank {rank}] Computing GRPO loss for {len(trajectories)} trajectories, "
                  f"local_forwards={local_forwards}, synced_forwards={synced_forwards}, advantages={advantages.tolist()}")

            try:
                with self.accelerator.autocast():
                    # 传入同步后的 forward 次数，确保所有 rank 执行相同次数的 forward
                    loss, num_valid = self.policy.compute_grpo_loss(trajectories, advantages, num_forwards=synced_forwards)

                    # 添加 EWC 正则化损失（如果使用 EWC 算法）
                    ewc_loss = torch.tensor(0.0, device=self.device)
                    if hasattr(self.cl_algorithm, 'compute_ewc_loss'):
                        unwrapped_model = self.accelerator.unwrap_model(self.policy.model)
                        ewc_loss = self.cl_algorithm.compute_ewc_loss(unwrapped_model)
                        if ewc_loss.item() > 0:
                            loss = loss + ewc_loss
                            if self.is_main_process():
                                print(f"  [EWC] Added EWC loss: {ewc_loss.item():.4f}")

                print(f"  [Rank {rank}] Loss computed: {loss.item():.4f}, num_valid={num_valid}")

                print(f"  [Rank {rank}] Entering backward...")
                self.accelerator.backward(loss / accum_steps)
                print(f"  [Rank {rank}] Backward done.")

                micro_count += 1

                step_metrics["loss"].append(float(loss.detach().float().item()))
                step_metrics["reward_mean"].append(global_mean_reward)
                step_metrics["reward_max"].append(float(np.max(local_rewards)))
                step_metrics["reward_min"].append(float(np.min(local_rewards)))
                step_metrics["reward_std"].append(float(np.std(local_rewards)) if len(local_rewards) > 1 else 0.0)
                step_metrics["num_valid_traj"].append(num_valid)

            except Exception as e:
                print(f"  [Rank {rank}] ✗ Loss computation failed: {e}")
                import traceback
                traceback.print_exc()
                # 做 dummy forward 补齐，避免死锁
                try:
                    remaining = synced_forwards - local_forwards
                    if remaining > 0:
                        print(f"  [Rank {rank}] Padding {remaining} dummy forwards after exception")
                        for _ in range(remaining):
                            self.policy._dummy_forward()
                    # 创建一个 dummy loss 并 backward
                    dummy_loss = self.policy._dummy_forward()
                    self.accelerator.backward(dummy_loss / accum_steps)
                    print(f"  [Rank {rank}] Backward done (with dummy).")
                    micro_count += 1
                except Exception as e2:
                    print(f"  [Rank {rank}] ✗ Dummy backward also failed: {e2}")

            # ========== Phase 7: Optimizer step ==========
            if micro_count % accum_steps == 0:
                self.accelerator.clip_grad_norm_(self.policy.model.parameters(), self.config.max_grad_norm)
                self.policy.optimizer.step()
                self.policy.optimizer.zero_grad()
                if self.policy.scheduler is not None:
                    self.policy.scheduler.step()

        # Final optimizer step if needed
        if micro_count % accum_steps != 0 and micro_count > 0:
            self.accelerator.clip_grad_norm_(self.policy.model.parameters(), self.config.max_grad_norm)
            self.policy.optimizer.step()
            self.policy.optimizer.zero_grad()
            if self.policy.scheduler is not None:
                self.policy.scheduler.step()

        self.cl_algorithm.post_step_hook(self, domain)

        # 清理显存，防止 OOM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Print step summary
        if self.is_main_process() and step_metrics:
            avg_loss = float(np.mean(step_metrics["loss"]))
            avg_reward = float(np.mean(step_metrics["reward_mean"]))
            print(f"\n[Step {step} Summary] loss={avg_loss:.4f}, avg_reward={avg_reward:.3f}")

        if step_metrics:
            return self._aggregate_metrics(step_metrics)
        return None

    def _aggregate_metrics(self, metrics: dict) -> dict:
        aggregated = {}
        for key, values in metrics.items():
            if not values:
                continue
            mean_value = float(np.mean(values))
            t = torch.tensor(mean_value, device=self.device)
            t = self.accelerator.reduce(t, reduction="mean")
            aggregated[key] = t.item()
        return aggregated

    def _sample_batch(self, train_tasks: list[Task], domain: str) -> list[Task]:
        batch = self.data_loader.sample_batch(domain, self.config.batch_size_per_gpu, split="train")
        return self.cl_algorithm.augment_batch(batch, domain)

    def _create_environment(self, domain: str):
        env_constructor = registry.get_env_constructor(domain)
        return env_constructor()

    def evaluate_all_tasks(self, current_task_idx: int):
        if not self.is_main_process():
            return
        results = {}
        # 只评估已训练的 domain（不包括最后一个用于泛化测试的 domain）
        for task_idx in range(current_task_idx + 1):
            domain = self.config.task_order[task_idx]
            results[domain] = self.evaluate_task_pass_at_k(domain)

        transfer_metrics = self._compute_transfer_metrics(results, current_task_idx)
        self.metrics.log_transfer(current_task_idx, transfer_metrics)

        buffer_stats = self.trajectory_buffer.get_statistics()
        self.metrics.log_buffer_stats(current_task_idx, buffer_stats)

    def evaluate_task_pass_at_k(self, domain: str, num_eval_tasks: int = None, num_samples: int = None, k: int = None) -> dict:
        """
        使用 pass@k 指标评估任务性能。

        pass@k 表示在 n 次尝试中至少有 k 次成功的概率。
        计算公式: pass@k = C(c, k) / C(n, k)，其中 c 是成功次数，n 是总尝试次数。

        Args:
            domain: 要评估的领域
            num_eval_tasks: 评估的任务数量
            num_samples: 每个任务生成的样本数
            k: pass@k 中的 k 值

        Returns:
            包含 pass_at_k_mean 等指标的字典
        """
        if not self.is_main_process():
            return {}

        import time
        import math

        # 使用配置中的默认值
        if num_eval_tasks is None:
            num_eval_tasks = self.config.num_eval_tasks
        if num_samples is None:
            num_samples = self.config.num_eval_samples
        if k is None:
            k = self.config.pass_at_k

        print(f"\n[Eval] Starting pass@{k} evaluation on {domain} with {num_eval_tasks} tasks, {num_samples} samples each...")
        self.policy.model.eval()
        eval_tasks = self.data_loader.get_eval_tasks(domain)[:num_eval_tasks]

        pass_at_k_scores = []
        all_rewards = []
        tool_accs = []

        with torch.no_grad():
            for idx, task in enumerate(eval_tasks):
                print(f"[Eval] Task {idx+1}/{len(eval_tasks)}: {task.id}", end=" ", flush=True)

                # 为每个任务生成多个样本
                task_rewards = []
                start_time = time.time()

                for sample_idx in range(num_samples):
                    env = self._create_environment(domain)
                    original_temp = self.policy.config.temperature
                    self.policy.config.temperature = 0.7  # 使用较高温度增加多样性

                    try:
                        trajectories = self.policy.generate_responses(task, env, 1, domain)
                        if trajectories:
                            reward_info = self.oracle.compute_reward(task, trajectories[0], domain, solo_mode=False)
                            task_rewards.append(reward_info.reward)

                            if reward_info.action_checks:
                                matches = sum(1 for ac in reward_info.action_checks if ac.action_match)
                                total = len(reward_info.action_checks)
                                tool_accs.append(matches / total if total > 0 else 0.0)
                    except Exception as e:
                        pass
                    finally:
                        self.policy.config.temperature = original_temp

                gen_time = time.time() - start_time

                # 计算该任务的 pass@k
                if len(task_rewards) >= k:
                    n = len(task_rewards)
                    c = sum(1 for r in task_rewards if r > 0.5)  # 成功次数

                    # pass@k = C(c, k) / C(n, k)
                    if c >= k:
                        pass_at_k = math.comb(c, k) / math.comb(n, k)
                    else:
                        pass_at_k = 0.0

                    pass_at_k_scores.append(pass_at_k)
                    all_rewards.extend(task_rewards)

                    print(f"({gen_time:.1f}s) -> pass@{k}={pass_at_k:.3f} (success={c}/{n})")
                else:
                    print(f"({gen_time:.1f}s) -> insufficient samples ({len(task_rewards)}/{k})")

        # 计算平均 pass@k
        if pass_at_k_scores:
            pass_at_k_mean = float(np.mean(pass_at_k_scores))
            print(f"[Eval] Completed: pass@{k}_mean={pass_at_k_mean:.3f} over {len(pass_at_k_scores)} tasks")

            return {
                "pass_at_k_mean": pass_at_k_mean,
                "pass_at_k_std": float(np.std(pass_at_k_scores)),
                "reward_mean": float(np.mean(all_rewards)) if all_rewards else 0.0,
                "reward_std": float(np.std(all_rewards)) if all_rewards else 0.0,
                "tool_accuracy": float(np.mean(tool_accs)) if tool_accs else 0.0,
                "num_evaluated": len(pass_at_k_scores),
                "k": k,
            }

        return {
            "pass_at_k_mean": 0.0,
            "pass_at_k_std": 0.0,
            "reward_mean": 0.0,
            "reward_std": 0.0,
            "tool_accuracy": 0.0,
            "num_evaluated": 0,
            "k": k,
        }

    def evaluate_task_pass_at_k_distributed(self, domain: str, num_eval_tasks: int = None, num_samples: int = None, k: int = None) -> dict:
        """
        分布式版本的 pass@k 评估，所有 rank 都参与生成。

        在 DeepSpeed ZeRO 模式下，generate_responses 需要所有 rank 参与，
        因此不能只在 main process 执行评估。

        Args:
            domain: 要评估的领域
            num_eval_tasks: 评估的任务数量
            num_samples: 每个任务生成的样本数
            k: pass@k 中的 k 值

        Returns:
            包含 pass_at_k_mean 等指标的字典（只在 main process 返回有效值）
        """
        import time
        import math

        # 使用配置中的默认值
        if num_eval_tasks is None:
            num_eval_tasks = self.config.num_eval_tasks
        if num_samples is None:
            num_samples = self.config.num_eval_samples
        if k is None:
            k = self.config.pass_at_k

        if self.is_main_process():
            print(f"\n[Eval] Starting pass@{k} evaluation on {domain} with {num_eval_tasks} tasks, {num_samples} samples each...")

        self.policy.model.eval()
        eval_tasks = self.data_loader.get_eval_tasks(domain)[:num_eval_tasks]

        pass_at_k_scores = []
        all_rewards = []
        tool_accs = []

        with torch.no_grad():
            for idx, task in enumerate(eval_tasks):
                if self.is_main_process():
                    print(f"[Eval] Task {idx+1}/{len(eval_tasks)}: {task.id}", end=" ", flush=True)

                # 为每个任务生成多个样本
                task_rewards = []
                start_time = time.time()

                for sample_idx in range(num_samples):
                    env = self._create_environment(domain)
                    original_temp = self.policy.config.temperature
                    self.policy.config.temperature = 0.7  # 使用较高温度增加多样性

                    try:
                        # 所有 rank 都参与生成
                        trajectories = self.policy.generate_responses(task, env, 1, domain)
                        if trajectories and self.is_main_process():
                            reward_info = self.oracle.compute_reward(task, trajectories[0], domain, solo_mode=False)
                            task_rewards.append(reward_info.reward)

                            if reward_info.action_checks:
                                matches = sum(1 for ac in reward_info.action_checks if ac.action_match)
                                total = len(reward_info.action_checks)
                                tool_accs.append(matches / total if total > 0 else 0.0)
                    except Exception as e:
                        if self.is_main_process():
                            print(f"[Eval] Error: {e}")
                    finally:
                        self.policy.config.temperature = original_temp

                    # 每个样本后同步，确保所有 rank 保持一致
                    self.accelerator.wait_for_everyone()

                gen_time = time.time() - start_time

                # 只在 main process 计算和打印结果
                if self.is_main_process():
                    # 计算该任务的 pass@k
                    if len(task_rewards) >= k:
                        n = len(task_rewards)
                        c = sum(1 for r in task_rewards if r > 0.5)  # 成功次数

                        # pass@k = C(c, k) / C(n, k)
                        if c >= k:
                            pass_at_k = math.comb(c, k) / math.comb(n, k)
                        else:
                            pass_at_k = 0.0

                        pass_at_k_scores.append(pass_at_k)
                        all_rewards.extend(task_rewards)

                        print(f"({gen_time:.1f}s) -> pass@{k}={pass_at_k:.3f} (success={c}/{n})")
                    else:
                        print(f"({gen_time:.1f}s) -> insufficient samples ({len(task_rewards)}/{k})")

        # 最终同步
        self.accelerator.wait_for_everyone()

        # 只在 main process 返回有效结果
        if self.is_main_process():
            if pass_at_k_scores:
                pass_at_k_mean = float(np.mean(pass_at_k_scores))
                print(f"[Eval] Completed: pass@{k}_mean={pass_at_k_mean:.3f} over {len(pass_at_k_scores)} tasks")

                return {
                    "pass_at_k_mean": pass_at_k_mean,
                    "pass_at_k_std": float(np.std(pass_at_k_scores)),
                    "reward_mean": float(np.mean(all_rewards)) if all_rewards else 0.0,
                    "reward_std": float(np.std(all_rewards)) if all_rewards else 0.0,
                    "tool_accuracy": float(np.mean(tool_accs)) if tool_accs else 0.0,
                    "num_evaluated": len(pass_at_k_scores),
                    "k": k,
                }

            return {
                "pass_at_k_mean": 0.0,
                "pass_at_k_std": 0.0,
                "reward_mean": 0.0,
                "reward_std": 0.0,
                "tool_accuracy": 0.0,
                "num_evaluated": 0,
                "k": k,
            }

        return {}

    def evaluate_generalization(self) -> dict:
        """
        评估模型在最后一个 domain（未训练）上的泛化性能。

        Returns:
            包含泛化性能指标的字典
        """
        if not self.is_main_process():
            return

        if len(self.config.task_order) < 2:
            print("[Generalization] Need at least 2 domains for generalization test")
            return {}

        # 最后一个 domain 用于泛化测试
        generalization_domain = self.config.task_order[-1]

        print(f"\n{'='*60}")
        print(f"[Generalization] Testing on unseen domain: {generalization_domain}")
        print(f"{'='*60}")

        results = self.evaluate_task_pass_at_k(generalization_domain)

        print(f"{'='*60}")
        print(f"[Generalization] Results on {generalization_domain}:")
        print(f"  pass@{results.get('k', self.config.pass_at_k)}_mean: {results.get('pass_at_k_mean', 0):.3f}")
        print(f"  reward_mean: {results.get('reward_mean', 0):.3f}")
        print(f"{'='*60}\n")

        return results

    def evaluate_task(self, domain: str, num_eval_tasks: int = None) -> dict:
        """保留原有的简单评估方法，用于训练过程中的快速评估"""
        if not self.is_main_process():
            return {}

        if num_eval_tasks is None:
            num_eval_tasks = self.config.num_eval_tasks

        import time
        print(f"\n[Eval] Starting evaluation on {domain} with {num_eval_tasks} tasks...")
        self.policy.model.eval()
        eval_tasks = self.data_loader.get_eval_tasks(domain)[:num_eval_tasks]

        rewards, tool_accs = [], []
        pass_count = 0

        with torch.no_grad():
            for idx, task in enumerate(eval_tasks):
                print(f"[Eval] Task {idx+1}/{len(eval_tasks)}: {task.id}", end=" ", flush=True)
                env = self._create_environment(domain)

                original_temp = self.policy.config.temperature
                self.policy.config.temperature = 0.1

                print("(generating...)", end=" ", flush=True)
                start_time = time.time()
                try:
                    trajectories = self.policy.generate_responses(task, env, 1, domain)
                    gen_time = time.time() - start_time
                    print(f"({gen_time:.1f}s)", end=" ", flush=True)
                except Exception as e:
                    print(f"-> ERROR: {e}")
                    self.policy.config.temperature = original_temp
                    continue

                self.policy.config.temperature = original_temp

                if not trajectories:
                    print("-> No trajectory generated")
                    continue

                reward_info = self.oracle.compute_reward(task, trajectories[0], domain, solo_mode=False)
                rewards.append(reward_info.reward)
                status = "✓" if reward_info.reward > 0.5 else "✗"
                print(f"-> reward={reward_info.reward:.3f} [{status}]")

                if reward_info.reward > 0.5:
                    pass_count += 1

                if reward_info.action_checks:
                    matches = sum(1 for ac in reward_info.action_checks if ac.action_match)
                    total = len(reward_info.action_checks)
                    tool_accs.append(matches / total if total > 0 else 0.0)

        print(f"[Eval] Completed: {len(rewards)} tasks evaluated, pass_rate={pass_count}/{len(rewards)}")

        if rewards:
            return {
                "reward_mean": float(np.mean(rewards)),
                "reward_std": float(np.std(rewards)),
                "pass_rate": pass_count / len(rewards),
                "tool_accuracy": float(np.mean(tool_accs)) if tool_accs else 0.0,
                "num_evaluated": len(rewards),
            }
        return {
            "reward_mean": 0.0,
            "reward_std": 0.0,
            "pass_rate": 0.0,
            "tool_accuracy": 0.0,
            "num_evaluated": 0,
        }

    def _compute_transfer_metrics(self, results: dict, current_task_idx: int) -> dict:
        """
        计算迁移指标，使用 pass@k_mean 作为主要性能指标。
        """
        # 获取训练的 domain 列表（不包括最后一个泛化测试 domain）
        train_domains = self.config.task_order[:-1] if len(self.config.task_order) > 1 else self.config.task_order

        # 使用 pass_at_k_mean 作为主要指标，如果没有则回退到 reward_mean
        def get_performance(result):
            return result.get("pass_at_k_mean", result.get("reward_mean", 0.0))

        if current_task_idx > 0:
            # 后向迁移：之前任务的平均性能
            prev = [get_performance(results[train_domains[i]]) for i in range(current_task_idx)]
            backward_transfer = float(np.mean(prev))
        else:
            backward_transfer = 0.0

        current_domain = train_domains[current_task_idx]
        current_performance = get_performance(results[current_domain])
        avg_performance = float(np.mean([get_performance(r) for r in results.values()]))

        return {
            "backward_transfer": backward_transfer,
            "current_performance": current_performance,
            "average_performance": avg_performance,
            "num_tasks_seen": current_task_idx + 1,
            "metric_type": "pass_at_k" if "pass_at_k_mean" in results.get(current_domain, {}) else "reward",
        }

    def save_checkpoint(self, task_idx: int):
        """
        保存 checkpoint。所有 rank 都需要调用此方法来保存各自的 optimizer state。
        """
        ckpt_dir = Path(self.config.log_dir) / f"checkpoint_task_{task_idx}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # 所有 rank 都调用 save_checkpoint 来保存各自的 optimizer state
        unwrapped = self.accelerator.unwrap_model(self.policy.model)
        self.policy.save_checkpoint(str(ckpt_dir / "model"), model_override=unwrapped)

        # 只有 main process 保存其他文件
        if self.is_main_process():
            self.trajectory_buffer.save(str(ckpt_dir / "trajectories.json"))
            self.metrics.save()

            import json
            with open(ckpt_dir / "config.json", "w") as f:
                json.dump(self.config.to_dict(), f, indent=2)

    def load_checkpoint(self, checkpoint_dir: str):
        self.policy.load_checkpoint(str(Path(checkpoint_dir) / "model"))

    def train_single_domain_only(self):
        """
        简化的单任务训练流程，用于训练 FWT baseline。
        只训练一个 domain，不计算 FWT/BWT 等指标。
        """
        assert len(self.config.task_order) == 1, "train_single_domain_only requires exactly one domain"
        domain = self.config.task_order[0]

        if self.is_main_process():
            print(f"\n{'='*60}")
            print(f"[Single Domain Training] {domain}")
            print(f"{'='*60}\n")
            # 启动进度条
            if self.metrics:
                self.metrics.start_task_progress(task_idx=0, domain=domain)

        # 训练
        self.train_task(domain, task_idx=0)

        if self.is_main_process():
            # 关闭进度条
            if self.metrics:
                self.metrics.close_task_progress()

        # 同步所有 rank
        self.accelerator.wait_for_everyone()

        # 保存模型 - 所有 rank 都需要保存 optimizer state
        save_dir = Path(self.config.log_dir).parent / "model"
        save_dir.mkdir(parents=True, exist_ok=True)

        unwrapped = self.accelerator.unwrap_model(self.policy.model)
        self.policy.save_checkpoint(str(save_dir), model_override=unwrapped)

        # 只有 main process 保存配置
        if self.is_main_process():
            import json
            with open(Path(self.config.log_dir).parent / "config.json", "w") as f:
                json.dump(self.config.to_dict(), f, indent=2)

            print(f"\n[Saved] Model saved to {save_dir}")

        self.accelerator.wait_for_everyone()

        if self.is_main_process():
            if self.metrics:
                self.metrics.save()
                self.metrics.close()

    def cleanup(self):
        try:
            self.accelerator.wait_for_everyone()
        finally:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()

