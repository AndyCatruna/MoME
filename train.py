import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskMOETrainer():
    def __init__(self, args, train_loader, device, optimizer, scheduler, criterion, miner=None):
        self.args = args
        self.train_loader = train_loader
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.personality_criterion, self.id_criterion, self.gender_criterion, self.bmi_criterion = criterion
        self.miner = miner

        self.id_alpha = self.args.id_alpha
        self.personality_alpha = self.args.personality_alpha
        self.bmi_alpha = self.args.bmi_alpha
        self.gen_alpha = self.args.gen_alpha

        # MOE loss coefficients
        self.load_balance_alpha = getattr(args, 'load_balance_alpha', 0.01)
        self.diversity_beta = getattr(args, 'diversity_beta', 0.01)
        self.entropy_gamma = getattr(args, 'entropy_gamma', 0.01)

    def load_balancing_loss(self, gate_scores, alpha=None):
        if alpha is None:
            alpha = self.load_balance_alpha
        
        # Average expert usage across batch and tasks
        mean_expert_usage = gate_scores.mean(dim=(0, 1))  # [num_experts]
        
        # Encourage uniform distribution (1/num_experts for each)
        target = torch.ones_like(mean_expert_usage) / len(mean_expert_usage)
        
        # MSE loss
        load_loss = ((mean_expert_usage - target) ** 2).sum()
        
        return alpha * load_loss

    def diversity_loss(self, gate_scores, beta=None):
        if beta is None:
            beta = self.diversity_beta
        
        # Average across batch dimension to get per-task distributions
        task_distributions = gate_scores.mean(dim=0)  # [num_tasks, num_experts]
        
        # Compute cosine similarity between task gate distributions
        normalized = F.normalize(task_distributions, p=2, dim=1)
        similarity_matrix = torch.mm(normalized, normalized.t())
        
        # Penalize high similarity (encourage low off-diagonal values)
        mask = 1 - torch.eye(similarity_matrix.size(0), device=gate_scores.device)
        diversity_loss = (similarity_matrix * mask).pow(2).sum() / (mask.sum() + 1e-8)
        
        return beta * diversity_loss

    def entropy_regularization(self, gate_scores, gamma=None):
        if gamma is None:
            gamma = self.entropy_gamma
        
        # Compute entropy for each task in each sample
        entropy = -torch.sum(gate_scores * torch.log(gate_scores + 1e-10), dim=2)  # [batch_size, num_tasks]
        
        # Average entropy across batch and tasks
        return gamma * entropy.mean()

    def train(self, model):
        model.train()
        total_train_loss = 0

        total_personality_loss = 0
        total_id_loss = 0
        total_gender_loss = 0
        total_bmi_loss = 0
        
        total_load_balance_loss = 0
        total_diversity_loss = 0
        total_entropy_loss = 0

        for i, data in enumerate(self.train_loader):
            poses = data['pose'].to(self.device)
            labels = data['label'][9:-1]

            self.optimizer.zero_grad()
            outputs = model(poses, return_gate_scores=True)
            if len(outputs) == 5:
                projection, personality_predictions, gender_predictions, bmi_predictions, gate_scores = outputs
            else:
                projection, personality_predictions, gender_predictions, bmi_predictions = outputs
                gate_scores = None
            loss = 0

            personality_loss = 0
            id_loss = 0
            gender_loss = 0
            bmi_loss = 0

            if self.args.predict_personality:
                for i in range(len(personality_predictions)):
                    personality_labels = labels[i].to(self.device)
                    personality_loss += self.personality_criterion(personality_predictions[i], personality_labels) * self.personality_alpha
            
            if self.args.predict_id:
                id_labels = data['label'][0].to(self.device)
                id_loss += self.id_criterion(projection, id_labels) * self.id_alpha
            
            if self.args.predict_gender:
                gender_labels = data['label'][7].to(self.device)
                gender_loss += self.gender_criterion(gender_predictions, gender_labels) * self.gen_alpha
            
            if self.args.predict_bmi:
                bmi_labels = data['label'][8].to(self.device).unsqueeze(1)
                bmi_loss += self.bmi_criterion(bmi_predictions, bmi_labels) * self.bmi_alpha

            # Compute MOE losses
            load_balance_loss = 0
            diversity_loss_val = 0
            entropy_loss = 0
            
            if gate_scores is not None and len(gate_scores) > 0:
                # gate_scores is a list of tensors, one per stage
                # Each tensor is [batch_size, num_tasks, num_experts]
                for stage_gate_scores in gate_scores:
                    load_balance_loss += self.load_balancing_loss(stage_gate_scores)
                    diversity_loss_val += self.diversity_loss(stage_gate_scores)
                    entropy_loss += self.entropy_regularization(stage_gate_scores)

            loss = personality_loss + id_loss + gender_loss + bmi_loss + load_balance_loss + diversity_loss_val + entropy_loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.clip)

            self.optimizer.step()

            total_train_loss += loss.item()
            
            if self.args.predict_personality:
                total_personality_loss += personality_loss.item()
            if self.args.predict_id:
                total_id_loss += id_loss.item()
            if self.args.predict_gender:
                total_gender_loss += gender_loss.item()
            if self.args.predict_bmi:
                total_bmi_loss += bmi_loss.item()
            
            total_load_balance_loss += load_balance_loss.item() if isinstance(load_balance_loss, torch.Tensor) else load_balance_loss
            total_diversity_loss += diversity_loss_val.item() if isinstance(diversity_loss_val, torch.Tensor) else diversity_loss_val
            total_entropy_loss += entropy_loss.item() if isinstance(entropy_loss, torch.Tensor) else entropy_loss

            if self.args.mode == 'debug':
                break

        if self.args.scheduler in ['step', 'cosine', 'cyclic']:
            self.scheduler.step()

        train_loss = np.round(total_train_loss, 3)
        personality_loss = np.round(total_personality_loss, 3)
        id_loss = np.round(total_id_loss, 3)
        gender_loss = np.round(total_gender_loss, 3)
        bmi_loss = np.round(total_bmi_loss, 3)
        load_balance_loss = np.round(total_load_balance_loss, 3)
        diversity_loss = np.round(total_diversity_loss, 3)
        entropy_loss = np.round(total_entropy_loss, 3)

        print("TRAIN LOSS: " + str(train_loss))
        print(f"MOE Losses - Load Balance: {load_balance_loss}, Diversity: {diversity_loss}, Entropy: {entropy_loss}")
        
        train_log_dict = {
            'loss': train_loss,
            'personality_loss': personality_loss,
            'id_loss': id_loss,
            'gender_loss': gender_loss,
            'bmi_loss': bmi_loss,
            'load_balance_loss': load_balance_loss,
            'diversity_loss': diversity_loss,
            'entropy_loss': entropy_loss
        }        

        return train_log_dict
