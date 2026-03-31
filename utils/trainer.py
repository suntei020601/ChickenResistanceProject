"""
训练器模块：
封装训练/验证循环、DEC目标分布更新、warmup与早停策略。
"""
import torch
import torch.nn as nn
import numpy as np


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=10, min_delta=0.001, verbose=True, mode="max"):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.mode = mode  # "max" 越大越好；"min" 越小越好
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_val_acc = 0.0
        self.best_epoch = 0

    def __call__(self, val_score, model, optimizer, epoch, save_path, history=None):
        score = val_score
        
        if self.best_score is None:
            self.best_score = score
            self.best_val_acc = score
            self.best_epoch = epoch
            self._save_checkpoint(model, optimizer, epoch, save_path, history)
        else:
            improved = False
            if self.mode == "max":
                improved = score >= self.best_score + self.min_delta
            elif self.mode == "min":
                improved = score <= self.best_score - self.min_delta
            else:
                raise ValueError("EarlyStopping.mode 必须为 'max' 或 'min'")

            if not improved:
                self.counter += 1
                if self.verbose:
                    print(f'  早停计数: {self.counter}/{self.patience}')
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.best_val_acc = score
                self.best_epoch = epoch
                self._save_checkpoint(model, optimizer, epoch, save_path, history)
                self.counter = 0
    
    def _save_checkpoint(self, model, optimizer, epoch, save_path, history):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': history
        }
        torch.save(checkpoint, save_path)


class Trainer:
    """模型训练器"""
    
    def __init__(self, model, criterion, optimizer, device, scheduler=None, cluster_warmup_epochs=0):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.cluster_warmup_epochs = int(cluster_warmup_epochs)
        self._lambda_cluster_base = float(getattr(criterion, "lambda_cluster", 1.0))
        self.cluster_freq = None
        self.p_train = None
        self.p_val = None
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'lr': []
        }
    
    def train_epoch(self, train_loader, epoch):
        """
        训练一个 epoch。
        说明：
        - 无监督聚类场景下，resistance_labels 通常为空；
        - 主要依赖 domain_loss + cluster_loss 相关项优化。
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        num_levels = len(self.model.masks)
        
        for batch in train_loader:
            x_levels = [batch[f'level_{i}'].to(self.device) for i in range(num_levels)]
            domain_labels = batch.get('domain', None)
            if domain_labels is not None:
                domain_labels = domain_labels.to(self.device)
            resistance_labels = batch.get('resistance', None)
            if resistance_labels is not None:
                resistance_labels = resistance_labels.to(self.device)
            
            # 动态 GRL 系数：随 epoch 增加，逐步增强域对抗
            grl_alpha = min(1.0, 0.1 + epoch * 0.02)
            
            outputs = self.model(x_levels, domain_labels=domain_labels, 
                                grl_alpha=grl_alpha)
            
            # 聚类目标分布（DEC 的 p 分布）
            cluster_targets = None
            if (outputs['cluster_prob'] is not None and 
                self.model.deep_cluster.cluster_centers is not None):
                if self.p_train is not None and "index" in batch:
                    idx = batch["index"].to(self.device)
                    cluster_targets = self.p_train[idx]
                else:
                    with torch.no_grad():
                        # 未启用固定 p 时，按当前 batch 的 q 动态计算目标分布
                        target_dist = self.model.deep_cluster.target_distribution(
                            outputs['cluster_prob'].detach(),
                            cluster_freq=self.cluster_freq
                        )
                    cluster_targets = target_dist
            
            # 计算损失
            loss, loss_components = self.criterion(
                outputs,
                resistance_labels=resistance_labels,
                domain_labels=domain_labels,
                cluster_targets=cluster_targets
            )
            
            # 反向传播与梯度裁剪
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            if resistance_labels is not None:
                preds = torch.argmax(outputs['resistance_pred'], dim=1)
                correct += (preds == resistance_labels).sum().item()
                total += resistance_labels.size(0)
        
        train_acc = None
        if total > 0:
            train_acc = correct / total
        return total_loss / len(train_loader), train_acc
    
    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        num_levels = len(self.model.masks)

        # 聚类模式下：无监督时用 silhouette 相关评分作为 val_acc（供早停使用）
        collect_for_sil = True
        emb_list = []
        pred_list = []
        
        with torch.no_grad():
            for batch in val_loader:
                x_levels = [batch[f'level_{i}'].to(self.device) for i in range(num_levels)]
                domain_labels = batch.get('domain', None)
                if domain_labels is not None:
                    domain_labels = domain_labels.to(self.device)
                resistance_labels = batch.get('resistance', None)
                if resistance_labels is not None:
                    resistance_labels = resistance_labels.to(self.device)
                    collect_for_sil = False
                
                outputs = self.model(x_levels, domain_labels=domain_labels)

                # 若可用则计算聚类目标分布，使 val_loss 包含 cluster_loss
                cluster_targets = None
                if (outputs['cluster_prob'] is not None and
                    self.model.deep_cluster.cluster_centers is not None):
                    if self.p_val is not None and "index" in batch:
                        idx = batch["index"].to(self.device)
                        cluster_targets = self.p_val[idx]
                    else:
                        # 与训练同口径：验证阶段也按 cluster_freq 构造目标分布
                        target_dist = self.model.deep_cluster.target_distribution(
                            outputs['cluster_prob'].detach(),
                            cluster_freq=self.cluster_freq
                        )
                        cluster_targets = target_dist
                
                loss, _ = self.criterion(
                    outputs,
                    resistance_labels=resistance_labels,
                    domain_labels=domain_labels,
                    cluster_targets=cluster_targets
                )
                
                total_loss += loss.item()
                if resistance_labels is not None:
                    preds = torch.argmax(outputs['resistance_pred'], dim=1)
                    correct += (preds == resistance_labels).sum().item()
                    total += resistance_labels.size(0)
                elif collect_for_sil:
                    if outputs.get("cluster_prob", None) is not None:
                        preds = torch.argmax(outputs["cluster_prob"], dim=1).detach().cpu().numpy()
                        emb = outputs.get("cluster_encoded", None)
                        if emb is not None:
                            emb = emb.detach().cpu().numpy()
                            emb_list.append(emb)
                            pred_list.append(preds)
        
        val_acc = None
        if total > 0:
            val_acc = correct / total
            return total_loss / len(val_loader), val_acc

        # 聚类模式返回 silhouette 评分（目标是最大化）
        if collect_for_sil and emb_list and pred_list:
            try:
                from sklearn.metrics import silhouette_score

                emb_all = np.concatenate(emb_list, axis=0)
                pred_all = np.concatenate(pred_list, axis=0)
                # 采样以避免 silhouette 计算过慢
                max_eval = 2000
                if emb_all.shape[0] > max_eval:
                    rng = np.random.default_rng(0)
                    idx = rng.choice(emb_all.shape[0], size=max_eval, replace=False)
                    emb_all = emb_all[idx]
                    pred_all = pred_all[idx]

                if len(np.unique(pred_all)) > 1 and emb_all.shape[0] > len(np.unique(pred_all)):
                    sil = float(silhouette_score(emb_all, pred_all))

                    # 额外加一个“分布熵”项，鼓励簇尽量均衡，避免塌缩到 1-2 簇
                    k = getattr(self.model.deep_cluster, "num_clusters", 3)
                    counts = np.bincount(pred_all.astype(int), minlength=k).astype(np.float64)
                    p = counts / (np.sum(counts) + 1e-10)
                    entropy = -np.sum(p * np.log(p + 1e-12))
                    entropy_norm = float(entropy / (np.log(k) + 1e-12))  # 0~1
                    min_frac = float(np.min(p))  # 最小簇占比；过小表示严重不均衡

                    # silhouette 高但“超大簇+极小簇”仍会出现；加入 min_frac 加权，避免早停锁死在第 1 轮劣解
                    val_acc = sil + 0.15 * entropy_norm + 2.5 * min_frac
            except Exception:
                # 评估失败时返回 None，由外层按 val_loss 兜底
                val_acc = None
        return total_loss / len(val_loader), val_acc
    
    def fit(self, train_loader, val_loader, epochs=50, 
            early_stopping=None, save_path='best_model.pth'):
        """完整训练流程"""
        print(f"\n{'='*60}")
        print("开始训练")
        print(f"{'='*60}\n")
        if early_stopping and self.cluster_warmup_epochs > 0:
            print(
                f"[Trainer] warmup 期间不更新早停/最佳模型；"
                f"自第 {self.cluster_warmup_epochs} 轮起（lambda_cluster 已满后）启用早停。"
            )

        for epoch in range(epochs):
            # 若数据集返回 index，则每轮预计算固定 target distribution，
            # 使训练更接近 DEC/IDEC，减少 batch 级目标漂移与塌缩。
            self.p_train = None
            self.p_val = None
            use_fixed_p = (
                getattr(train_loader.dataset, "return_index", False)
                and getattr(val_loader.dataset, "return_index", False)
            )
            # 若数据集包含 index，可在“全数据层面”生成固定目标分布，更稳定

            # 计算全局簇频次，用于稳定 target_distribution（避免塌缩）
            self.cluster_freq = None
            self.model.eval()
            if use_fixed_p:
                # 1) 计算 train/val 的 q_all（按 index 回填）
                n_train = len(train_loader.dataset)
                n_val = len(val_loader.dataset)
                q_all_train = None
                q_all_val = None
                K = None

                with torch.no_grad():
                    for batch in train_loader:
                        num_levels = len(self.model.masks)
                        x_levels = [batch[f'level_{i}'].to(self.device) for i in range(num_levels)]
                        dom = batch.get("domain", None)
                        if dom is not None:
                            dom = dom.to(self.device)
                        outputs = self.model(x_levels, domain_labels=dom)
                        q = outputs.get('cluster_prob', None)
                        if q is None:
                            continue
                        if K is None:
                            K = q.size(1)
                            q_all_train = torch.zeros(n_train, K, device=self.device)
                            q_all_val = torch.zeros(n_val, K, device=self.device)
                        idx = batch["index"].to(self.device)
                        q_all_train[idx] = q.detach()

                    for batch in val_loader:
                        num_levels = len(self.model.masks)
                        x_levels = [batch[f'level_{i}'].to(self.device) for i in range(num_levels)]
                        dom = batch.get("domain", None)
                        if dom is not None:
                            dom = dom.to(self.device)
                        outputs = self.model(x_levels, domain_labels=dom)
                        q = outputs.get('cluster_prob', None)
                        if q is None:
                            continue
                        idx = batch["index"].to(self.device)
                        q_all_val[idx] = q.detach()

                # 2) 基于 q_all 计算全局 cluster_freq 与固定 p 分布
                if q_all_train is not None:
                    self.cluster_freq = torch.sum(q_all_train, dim=0)
                    self.p_train = self.model.deep_cluster.target_distribution(
                        q_all_train, cluster_freq=self.cluster_freq
                    ).detach()
                    self.p_val = self.model.deep_cluster.target_distribution(
                        q_all_val, cluster_freq=self.cluster_freq
                    ).detach()
            else:
                q_list = []
                with torch.no_grad():
                    for batch in train_loader:
                        num_levels = len(self.model.masks)
                        x_levels = [batch[f'level_{i}'].to(self.device) for i in range(num_levels)]
                        dom = batch.get("domain", None)
                        if dom is not None:
                            dom = dom.to(self.device)
                        outputs = self.model(x_levels, domain_labels=dom)
                        q = outputs.get('cluster_prob', None)
                        if q is not None:
                            q_list.append(q.detach().cpu())
                if q_list:
                    q_all = torch.cat(q_list, dim=0)
                    self.cluster_freq = torch.sum(q_all, dim=0).to(self.device)

            self.model.train()

            if self.cluster_warmup_epochs > 0:
                w = min(1.0, float(epoch + 1) / float(self.cluster_warmup_epochs))
                self.criterion.lambda_cluster = self._lambda_cluster_base * w
            else:
                self.criterion.lambda_cluster = self._lambda_cluster_base
            # warmup: 前几轮逐步放大 cluster loss 权重，减少早期不稳定

            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # 验证
            val_loss, val_acc = self.validate(val_loader)
            
            # 学习率调度
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler:
                if isinstance(self.scheduler, 
                             torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # 打印进度
            if train_acc is not None and val_acc is not None:
                print(
                    f'Epoch [{epoch+1:3d}/{epochs}] | '
                    f'Train: {train_loss:.4f}/{train_acc:.3f} | '
                    f'Val: {val_loss:.4f}/{val_acc:.3f} | '
                    f'LR: {current_lr:.6f}'
                )
            else:
                print(
                    f'Epoch [{epoch+1:3d}/{epochs}] | '
                    f'Train: {train_loss:.4f} | Val: {val_loss:.4f} | '
                    f'LR: {current_lr:.6f}'
                )
            
            # 打印关键指标
            if (epoch + 1) % 10 == 0:
                key_indicators = self.model.get_key_indicators(top_k=3)
                print(f"  关键指标: {key_indicators}")
            
            # 早停检查（聚类 warmup 未满时跳过，避免在 lambda_cluster 很小时锁死“假最佳”）
            if early_stopping:
                score = val_acc if val_acc is not None else val_loss
                # 与 ramp 对齐：第 epoch 轮训练中 lambda_cluster ∝ (epoch+1)/N，第 N 轮起已满
                warmup_done = (
                    self.cluster_warmup_epochs <= 0
                    or (epoch + 1) >= self.cluster_warmup_epochs
                )
                if warmup_done:
                    early_stopping(
                        score, self.model, self.optimizer, epoch, save_path, self.history
                    )
                    if early_stopping.early_stop:
                        print(
                            f"\n早停! 最佳验证评分: {early_stopping.best_val_acc:.4f} "
                            f"(第{early_stopping.best_epoch + 1}轮)"
                        )
                        break
        
        return self.model, self.history
    
    def init_cluster_centers(self, train_loader):
        """初始化聚类中心"""
        self.model.eval()
        all_features = []
        
        with torch.no_grad():
            for batch in train_loader:
                num_levels = len(self.model.masks)
                x_levels = [batch[f'level_{i}'].to(self.device) for i in range(num_levels)]
                dom = batch.get("domain", None)
                if dom is not None:
                    dom = dom.to(self.device)
                outputs = self.model(x_levels, domain_labels=dom)
                all_features.append(outputs['fused_features'])
        
        if all_features:
            all_features = torch.cat(all_features, dim=0)
            self.model.deep_cluster.initialize_centers(all_features)
            print("[OK] 聚类中心已初始化")
