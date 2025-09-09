#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import random  
import pickle

from .layers import LoRALayer 
from typing import Optional, List 


class SVDLinear(nn.Linear, LoRALayer):
    # SVD-based adaptation implemented in a dense layer
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False, 
        merge_weights: bool = True,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        # Actual trainable parameters
        if r > 0:
            self.lora_A = nn.Parameter(
                self.weight.new_zeros((r, in_features))
            )
            self.lora_E = nn.Parameter(
                self.weight.new_zeros(r, 1)
            ) 
            self.loraE_mask = nn.Parameter(
                self.weight.new_ones(r, 1), requires_grad=False
            ) 
            self.lora_B = nn.Parameter(
                self.weight.new_zeros((out_features, r))
            )
            self.ranknum = nn.Parameter(
                self.weight.new_zeros(1), requires_grad=False
            )
            self.scale_const = nn.Parameter(
                self.weight.new_ones(1), requires_grad=False
            )
            self.ranknum.data.fill_(float(self.r))
            self.scaling = self.lora_alpha if self.lora_alpha>0 else float(self.r)   
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
            self.loraE_mask.requires_grad = False
            self.ranknum.requires_grad = False
            
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # initialize A,B the same way as the default for nn.Linear 
            # and E (singular values) for zero 
            nn.init.zeros_(self.lora_E)
            nn.init.ones_(self.scale_const)
            # nn.init.ones_(self.loraE_mask)
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            nn.init.normal_(self.lora_B, mean=0.0, std=0.02)

    def train(self, mode: bool = True):
        def T(w):
            return w.T if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if self.merge_weights and self.merged:
            # Make sure that the weights are not merged
            if self.r > 0:
                self.weight.data -= T(
                    (self.lora_B *self.scale_const) @ ((self.lora_A*self.scale_const)*((self.lora_E*self.loraE_mask)*self.scale_const))
                ) * self.scaling / (self.ranknum+1e-5)
            self.merged = False
    
    def eval(self):
        def T(w):
            return w.T if self.fan_in_fan_out else w
        nn.Linear.eval(self)
        if self.merge_weights and not self.merged:
            # Merge the weights and mark it
            if self.r > 0:
                self.weight.data += T(
                    (self.lora_B*self.scale_const) @ ((self.lora_A*self.scale_const) * ((self.lora_E * self.loraE_mask)*self.scale_const))
                ) * self.scaling / (self.ranknum+1e-5)
            self.merged = True

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.T if self.fan_in_fan_out else w
        if self.r > 0 and not self.merged:
            result = F.linear(x, T(self.weight), bias=self.bias)
            if self.r > 0:
                result += (
                    self.lora_dropout(x) @ ((self.lora_A*self.scale_const) * ((self.lora_E * self.loraE_mask)*self.scale_const)).T @ (self.lora_B*self.scale_const).T
                ) * self.scaling / (self.ranknum+1e-5)
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)



class RankAllocator(object):
    """
    The RankAllocator for AdaLoRA Model that will be called every training step. 
    Paper: https://openreview.net/pdf?id=lq62uWRJjiY

    Args:
        model: the model that we apply AdaLoRA to.
        lora_r (`int`): The initial rank for each incremental matrix.
        target_rank (`int`): The target average rank of incremental matrix.
        init_warmup (`int`): The steps of initial fine-tuning warmup.
        final_warmup (`int`): The step of final fine-tuning.
        mask_interval (`int`): The time internval between two budget allocations.
        beta1 (`float`): The hyperparameter of EMA for sensitivity smoothing.
        beta2 (`float`): The hyperparameter of EMA for undertainty quantification.
        total_step (`int`): The total training steps, correctly configured before training.
        target_total_rank (`Optinal[int]`): The speficified final total rank. 
        tb_writter (`SummaryWriter`): Tensorboard SummaryWriter. 
        tb_writter_loginterval (`int`): The logging interval of SummaryWriter. 
    """
    def __init__(
        self, model, 
        lora_r:int,
        target_rank:int, 
        init_warmup:int, 
        final_warmup:int,
        mask_interval:int,
        beta1:float, 
        beta2:float, 
        total_step:Optional[int]=None, 
        target_total_rank:Optional[int]=None,
        percentage:Optional[float]=None,
        tb_writter=None,
        tb_writter_loginterval:int=500, 
    ):
        self.ave_target_rank = target_rank 
        self.target_rank = target_total_rank
        self.percentage = percentage
        self.lora_init_rank = lora_r 
        self.initial_warmup = init_warmup
        self.final_warmup = final_warmup 
        self.mask_interval = mask_interval
        self.beta1 = beta1
        self.beta2 = beta2
        self.total_step = total_step

        self.model = model
        self.ipt = {} 
        self.exp_avg_ipt = {}
        self.exp_avg_unc = {}
        self.cat_ipt = {}
        self.rank_pattern = {} 
        self.get_lora_param_name()

        self.tb_writter = tb_writter
        self.log_interval = tb_writter_loginterval 

        assert (self.beta1<1 and self.beta1>0)
        assert (self.beta2<1 and self.beta2>0)

    def set_total_step(self, total_step:int): 
        # Set total step number 
        self.total_step = total_step
        assert self.total_step>self.initial_warmup+self.final_warmup

    def get_rank_pattern(self):
        # Return rank pattern 
        return self.rank_pattern

    def get_lora_param_name(self):
        # Prepare the budget scheduler 
        self.name_set = set() 
        self.total_rank = 0 
        self.shape_dict = {}
        for n,p in self.model.named_parameters():
            if "lora_A" in n: 
                name_mat = n.replace("lora_A", "%s")
                self.name_set.add(name_mat)
                self.total_rank += p.size(0) 
                self.shape_dict[n] = p.shape
            if "lora_B" in n:
                self.shape_dict[n] = p.shape
        self.name_set = list(sorted(self.name_set)) 
        if self.target_rank is None:
            self.target_rank = self.ave_target_rank * len(self.name_set) 

    def schedule_threshold(self, step:int):
        # Global budget schedule
        mask_ind = False 
        target_rank = self.target_rank 
        initial_warmup = self.initial_warmup 
        final_warmup = self.final_warmup 
        total_step = self.total_step 
        self.global_step = step
        if step <= initial_warmup: 
            # Initial warmup 
            curr_rank = self.total_rank 
            mask_ind = False 
        elif step > total_step - final_warmup: 
            # Final fine-tuning 
            curr_rank = self.target_rank 
            # Fix the rank pattern by 
            # always masking the same unimportant singluar values 
            mask_ind = True 
        else: 
            # Budget decreasing 
            mul_coeff = 1-(step-initial_warmup)/(total_step-final_warmup-initial_warmup)
            curr_rank = target_rank + (self.total_rank-target_rank)*(mul_coeff**3)
            curr_rank = int(curr_rank)
            mask_ind = True if step % self.mask_interval == 0 else False 
        return curr_rank, mask_ind 
    
    
    # def compute_svd_orth_regu(self, model):
    #     regu_loss = None 
    #     num_param = 0 
    #     for n,p in model.named_parameters():
    #         if "lora_A" in n or "lora_B" in n:
    #             para_cov = p @ p.T if "lora_A" in n else p.T @ p 
    #             I = torch.eye(*para_cov.size(), out=torch.empty_like(para_cov))
    #             #创建单位矩阵：使用 torch.eye 创建一个与 para_cov 形状相同的单位矩阵 I。out=torch.empty_like(para_cov) 表示将结果存储在与 para_cov 相同形状的张量中。
    #             I.requires_grad = False
    #             num_param += 1
    #             if regu_loss is None:
    #                 regu_loss = torch.norm(para_cov-I, p="fro")
    #             else:
    #                 regu_loss += torch.norm(para_cov-I, p="fro") 
    #             #更新计数和损失：num_param：每找到一个参与正则化的参数，计数加 1。如果 regu_loss 为 None，则将协方差矩阵与单位矩阵之间的 Frobenius 范数赋值给 regu_loss；否则，将该范数累加到 regu_loss 中。
    #     return regu_loss/num_param   
    
    def compute_svd_orth_regu(self, model):
        regu_loss = 0.0
        num_param = 0

        for n, p in model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                # 安全创建参数副本（禁用原地操作）
                param_clone = p.detach().clone().requires_grad_(False)

                # 条件判断矩阵乘积方向
                if "lora_A" in n:
                    cov_matrix = param_clone @ param_clone.T  # [r, h] -> [r, r]
                else:
                    cov_matrix = param_clone.T @ param_clone  # [h, r] -> [r, r]

                # 安全创建单位矩阵（脱离计算图）
                identity = torch.eye(
                    cov_matrix.size(0), 
                    device=cov_matrix.device,
                    dtype=cov_matrix.dtype
                ).requires_grad_(False)

                # 计算Frobenius范数（显式分离梯度）
                diff_matrix = cov_matrix - identity
                current_loss = torch.linalg.matrix_norm(diff_matrix, ord='fro')

                # 累加损失（保持类型一致性）
                regu_loss = regu_loss + current_loss
                num_param += 1

        # 防止除零错误并返回平均损失
        return regu_loss / max(num_param, 1) if num_param > 0 else 0.0
    
    
    def update_ipt(self, model, InPut):  
        total_grad = {}
        # original_param = {}
        # for n, p in model.named_parameters():  
        #         if "lora_" in n: 
        #             if n not in original_param:
        #                 original_param[n] = p.data.clone()
        
        
        model.zero_grad()
        # retain_graph = True
        random_number = random.randint(1, 10)
        interpolated_scale = (float(random_number) / 10) * torch.ones(1, device='cuda')
        for n, p in model.named_parameters():  
            if "scale_const" in n: 
                # baseline = torch.zeros_like(p)
                # interpolated_params = baseline + (float(i+1) / 50) * (original_param[n] - baseline)
                p.data = interpolated_scale.clone() 
        # if i == (step-1):
            retain_graph = False
        outputs = model(**InPut)
        loss = outputs.loss
        regu_loss = self.compute_svd_orth_regu(model)
        loss_item = loss+ regu_loss
        loss_item.backward(retain_graph=retain_graph)
        for n, p in model.named_parameters():  
            if "lora_" in n:                    
                temp = p.grad
                if n not in total_grad:
                    total_grad[n] = p.grad/interpolated_scale*p
                else:
                    total_grad[n] += p.grad/interpolated_scale*p 
        # for n, p in model.named_parameters():  
        #     if "scale_const" in n: 
        #         # baseline = torch.zeros_like(p)
        #         # interpolated_params = baseline + (float(i+1) / 50) * (original_param[n] - baseline)
        #         p.data = torch.ones(1, device='cuda')
        
        
        # step = 10
        # for i in range(step):
        #     model.zero_grad()
        #     retain_graph = True
        #     interpolated_scale = (float(i+1) / step) * torch.ones(1, device='cuda')
        #     for n, p in model.named_parameters():  
        #         if "scale_const" in n: 
        #             # baseline = torch.zeros_like(p)
        #             # interpolated_params = baseline + (float(i+1) / 50) * (original_param[n] - baseline)
        #             p.data = interpolated_scale.clone() 
        #     # if i == (step-1):
        #     #     retain_graph = False
        #     outputs = model(**InPut)
        #     loss = outputs.loss
        #     regu_loss = self.compute_svd_orth_regu(model)
        #     loss_item = loss+ regu_loss
        #     loss_item.backward(retain_graph=retain_graph)
        #     for n, p in model.named_parameters():  
        #         if "lora_" in n:                    
        #             temp = p.grad
        #             if n not in total_grad:
        #                 total_grad[n] = p.grad/interpolated_scale*p/step
        #             else:
        #                 total_grad[n] += p.grad/interpolated_scale*p/step  
        
        
        # for n, p in model.named_parameters():  
        #         if "lora_" in n: 
        #             p.data = original_param[n].data.clone() 
        # print(total_grad)
        for n, p in model.named_parameters():  
            if "lora_" in n:   
                if n not in self.ipt:  
                    self.ipt[n] = torch.zeros_like(p)  
                    self.exp_avg_ipt[n] = torch.zeros_like(p)   
                    self.exp_avg_unc[n] = torch.zeros_like(p)   
                with torch.no_grad():  
                    # Calculate sensitivity   
                    self.ipt[n] = total_grad[n].abs().detach()  
                    # Update sensitivity   
                    self.exp_avg_ipt[n] = self.beta1 * self.exp_avg_ipt[n] + \
                                        (1 - self.beta1) * self.ipt[n]  
                    # Update uncertainty   
                    self.exp_avg_unc[n] = self.beta2 * self.exp_avg_unc[n] + \
                                        (1 - self.beta2) * (self.ipt[n] - self.exp_avg_ipt[n]).abs()  

    def calculate_score(self, n, p=None, metric="ipt"):  
        if metric == "ipt":  
            # Combine the sensitivity and uncertainty for the entire matrix  
            ipt_score = self.exp_avg_ipt[n] * self.exp_avg_unc[n]  #除一下试试
        elif metric == "mag":  
            ipt_score = p.abs().detach().clone()   
        else:  
            raise ValueError("Unexpected Metric: %s" % metric)  
        return ipt_score   

    def _combine_ipt(self, ipt_E, ipt_AB):  
        # Combine the importance scores for the entire matrix  
        sum_ipt = ipt_E + ipt_AB.sum(dim=1, keepdim=True)  # 这里假设 ipt_E 和 ipt_AB 都是矩阵  
        return sum_ipt 
    


    def mask_to_target_rank(self, model, curr_rank):   
        is_dict = {}  
        combine_dict = {}  
        score_valuies = {}
        singular_dict = {} 
        # score_to_save = {}
        
        r = 3

        # Calculate the importance score for each sub matrix   
        for n, p in model.named_parameters():   
            if "lora_A" in n:   
                ipt_score = self.calculate_score(n, metric="ipt")  
                # if n == "deberta.encoder.layer.4.intermediate.dense.lora_A":
                #     score_to_save[n] = ipt_score
                #     print(n)
                #     print(ipt_score)
                # elif n == "deberta.encoder.layer.1.output.dense.lora_A":
                #     score_to_save[n] = ipt_score
                #     print(n)
                #     print(ipt_score)
                ipt_score_mean = ipt_score.mean()  
                name_mat = n.replace("lora_A", "lora_E")  
                r = p.size(0) 
                if name_mat not in combine_dict:   
                    combine_dict[name_mat] = ipt_score_mean
                else:  
                    combine_dict[name_mat] += ipt_score_mean  
            if "lora_B" in n:   
                ipt_score = self.calculate_score(n, metric="ipt") 
                # score_example = ipt_score
                # if n == "deberta.encoder.layer.4.intermediate.dense.lora_B":
                #     score_to_save[n] = ipt_score
                #     print(n)
                #     print(ipt_score)
                # elif n == "deberta.encoder.layer.1.output.dense.lora_B":
                #     score_to_save[n] = ipt_score
                #     print(n)
                #     print(ipt_score)
                # print(n)
                # print(score_example)
                ipt_score_mean = ipt_score.mean()
                name_mat = n.replace("lora_B", "lora_E")  
                if name_mat not in combine_dict:   
                    combine_dict[name_mat] = ipt_score_mean
                else:  
                    combine_dict[name_mat] += ipt_score_mean  
            if "lora_E" in n:  
                ipt_score = self.calculate_score(n, p=p, metric="ipt")    
                # if n == "deberta.encoder.layer.4.intermediate.dense.lora_E":
                #     score_to_save[n] = ipt_score
                #     print(n)
                #     print(ipt_score)
                # elif n == "deberta.encoder.layer.1.output.dense.lora_E":
                #     score_to_save[n] = ipt_score
                #     print(n)
                #     print(ipt_score)
                ipt_score_mean = ipt_score.mean() 
                name_mat = n.replace("lora_E", "lora_E")  
                if name_mat not in combine_dict:   
                    combine_dict[name_mat] = ipt_score_mean
                else:  
                    combine_dict[name_mat] += ipt_score_mean   

        # # Combine the importance scores   
        # all_is = []  
        # for name_mat in combine_dict:   
        #     ipt_E = singular_dict[name_mat]   
        #     ipt_AB = torch.cat(combine_dict[name_mat], dim=1)  
        #     sum_ipt = self._combine_ipt(ipt_E, ipt_AB)  
        #     name_E = name_mat % "lora_E"  
        #     is_dict[name_E] = sum_ipt.view(-1, 1)  
        #     all_is.append(sum_ipt.view(-1))  

        # Calculate the masking threshold  
        
        with open(f'combin_dict_score.pkl', 'wb') as f:  
            pickle.dump(combine_dict, f)
            
        combine_values = sorted(combine_dict.values(), reverse=True)  
        # print(combine_values)
        # print(combine_dict)
        # print(combine_dict.values())

        # Get the kth largest value
        
        if self.percentage is None:
            self.percentage = 0.5
        
        k = math.ceil(len(combine_dict) * self.percentage)
        # print(len(combine_values))
        # print(k)
        mask_threshold = combine_values[k-1] 
        # print(mask_threshold)
        
        # mask_threshold = torch.kthvalue(torch.cat(all_is), (self.total_rank - curr_rank))[0].item()  

        rank_dict = {}  
        # Mask out unimportant singular values   
        with torch.no_grad():  
            curr_sum_rank = 0  
            sum_param = 0  
            for n, p in model.named_parameters():  
                if "lora_E" in n: 
                    if combine_dict[n] <= mask_threshold:  
                        p.fill_(0.0)
                        ranknum = 0
                    else:
                        ranknum = self.lora_init_rank
                    temp = p.clone()  
                    temp.requires_grad = False
                    rank_dict[n] = temp  

                    if self.tb_writter is not None and self.global_step % self.log_interval == 0:  
                        self.tb_writter.add_scalar("Ranknum/%s" % (n,), ranknum, self.global_step)   
                        self.rank_pattern[n] = ranknum   
                        curr_sum_rank += ranknum   
                        sum_param += ranknum * self.shape_dict[n.replace("lora_E", "lora_A")][1]  
                        sum_param += ranknum * self.shape_dict[n.replace("lora_E", "lora_B")][0]  

            if self.tb_writter is not None and self.global_step % self.log_interval == 0:  
                self.tb_writter.add_scalar("Budget/total_rank", curr_sum_rank, self.global_step)  
                self.tb_writter.add_scalar("Budget/mask_threshold", mask_threshold, self.global_step)  
                self.tb_writter.add_scalar("Budget/sum_param", sum_param, self.global_step)  

        return mask_threshold, rank_dict  


#     def update_ipt(self, model): 
#         for n,p in model.named_parameters():
#             if "lora_" in n: 
#                 if n not in self.ipt:
#                     self.ipt[n] = torch.zeros_like(p)
#                     self.exp_avg_ipt[n] = torch.zeros_like(p) 
#                     self.exp_avg_unc[n] = torch.zeros_like(p) 
#                 with torch.no_grad():
#                     # Calculate sensitivity 
#                     self.ipt[n] = (p * p.grad).abs().detach()
#                     # Update sensitivity 
#                     self.exp_avg_ipt[n] = self.beta1 * self.exp_avg_ipt[n] + \
#                                         (1-self.beta1)*self.ipt[n]
#                     # Update uncertainty 
#                     self.exp_avg_unc[n] = self.beta2 * self.exp_avg_unc[n] + \
#                                         (1-self.beta2)*(self.ipt[n]-self.exp_avg_ipt[n]).abs()

#     def calculate_score(self, n, p=None, metric="ipt"):
#         if metric == "ipt":
#             # Combine the senstivity and uncertainty 
#             ipt_score = self.exp_avg_ipt[n] * self.exp_avg_unc[n]
#         elif metric == "mag":
#             ipt_score = p.abs().detach().clone() 
#         else:
#             raise ValueError("Unexcptected Metric: %s"%metric)
#         return ipt_score 

#     def _combine_ipt(self, ipt_E, ipt_AB):
#         ipt_AB = ipt_AB.sum(dim=1, keepdim=False)
#         sum_ipt = ipt_E.view(-1) + ipt_AB.view(-1)
#         return sum_ipt

#     def mask_to_target_rank(self, model, curr_rank): 
#         is_dict = {}
#         combine_dict = {} 
#         singular_dict = {}
#         # Calculate the importance score for each sub matrix 
#         for n,p in model.named_parameters(): 
#             if "lora_A" in n: 
#                 rdim, hdim_a = p.shape
#                 ipt_score = self.calculate_score(n, metric="ipt")
#                 comb_ipt = torch.mean(ipt_score, dim=1, keepdim=True)
#                 name_mat = n.replace("lora_A", "%s")
#                 if name_mat not in combine_dict: 
#                     combine_dict[name_mat] = [comb_ipt]
#                 else:
#                     combine_dict[name_mat].append(comb_ipt)
#             if "lora_B" in n: 
#                 hdim_b, rdim = p.shape 
#                 ipt_score = self.calculate_score(n, metric="ipt")
#                 comb_ipt = torch.mean(ipt_score, dim=0, keepdim=False).view(-1, 1)
#                 name_mat = n.replace("lora_B", "%s")
#                 if name_mat not in combine_dict: 
#                     combine_dict[name_mat] = [comb_ipt]
#                 else:
#                     combine_dict[name_mat].append(comb_ipt)
#             if "lora_E" in n:
#                 ipt_score = self.calculate_score(n, p=p, metric="ipt")                
#                 name_mat = n.replace("lora_E", "%s")
#                 singular_dict[name_mat] = ipt_score

#         # Combine the importance scores 
#         all_is = []
#         for name_mat in combine_dict: 
#             ipt_E = singular_dict[name_mat] 
#             ipt_AB = torch.cat(combine_dict[name_mat], dim=1)
#             sum_ipt = self._combine_ipt(ipt_E, ipt_AB)
#             name_E = name_mat%"lora_E"
#             is_dict[name_E] = sum_ipt.view(-1, 1)
#             all_is.append(sum_ipt.view(-1))

#         # Calculate the masking threshold 
#         mask_threshold = torch.kthvalue(torch.cat(all_is), (self.total_rank-curr_rank))[0].item()

#         rank_dict = {}
#         # Mask out unimportant singular values 
#         with torch.no_grad():
#             curr_sum_rank = 0
#             sum_param = 0
#             for n,p in model.named_parameters():
#                 if "lora_E" in n: 
#                     p.data.masked_fill_(is_dict[n]<=mask_threshold, 0.0)
#                     ranknum = (is_dict[n]>mask_threshold).sum().item() 
#                     rank_dict[n] = p

#                     if self.tb_writter is not None and self.global_step%self.log_interval==0:
#                         self.tb_writter.add_scalar("Ranknum/%s"%(n,), ranknum, self.global_step) 
#                         self.rank_pattern[n] = ranknum 
#                         curr_sum_rank += ranknum 
#                         sum_param += ranknum*self.shape_dict[n.replace("lora_E", "lora_A")][1]  
#                         sum_param += ranknum*self.shape_dict[n.replace("lora_E", "lora_B")][0]  

#             if self.tb_writter is not None and self.global_step%self.log_interval==0:
#                 self.tb_writter.add_scalar("Budget/total_rank", curr_sum_rank, self.global_step)
#                 self.tb_writter.add_scalar("Budget/mask_threshold", mask_threshold, self.global_step)
#                 self.tb_writter.add_scalar("Budget/sum_param", sum_param, self.global_step)

#         return mask_threshold, rank_dict


    def update_and_mask(self, model, global_step, InPuT):
        if global_step<self.total_step-self.final_warmup:
            # Update importance scores element-wise 
            self.update_ipt(model, InPuT)
            # do not update ipt during final fine-tuning 
        # Budget schedule
        curr_rank, mask_ind = self.schedule_threshold(global_step)
        if mask_ind:
            # Mask to target budget 
            mask_threshold, rank_dict = self.mask_to_target_rank(model, curr_rank) 
        else:
            mask_threshold = None 
            rank_dict = {}
        self._maybe_tb_writter_log(model)
        return curr_rank, mask_threshold, rank_dict

    def _maybe_tb_writter_log(self, model):
        if self.tb_writter is not None and self.global_step%self.log_interval==0:
            with torch.no_grad():
                regu_loss = []
                for n,p in model.named_parameters():
                    if "lora_A" in n or "lora_B" in n:
                        mat = p.data.detach().clone()
                        mat_cov = mat @ mat.T if "lora_A" in n else mat.T @ mat 
                        I = torch.eye(*mat_cov.size(), out=torch.empty_like(mat_cov))
                        I.requires_grad = False
                        orth_regu = torch.norm(mat_cov-I, p="fro")
                        regu_loss.append(orth_regu.item())
                        self.tb_writter.add_scalar(
                            "Orth_regu_loss/%s"%n, orth_regu.item(), self.global_step
                        )
                self.tb_writter.add_scalar(
                    "train/orth_regu_loss", sum(regu_loss)/len(regu_loss), self.global_step
                )





def compute_orth_regu(model, regu_weight=0.1):
    # The function to compute orthongonal regularization for SVDLinear in `model`. 
    regu_loss, num_param = 0., 0
    for n,p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            para_cov = p @ p.T if "lora_A" in n else p.T @ p 
            I = torch.eye(*para_cov.size(), out=torch.empty_like(para_cov))
            I.requires_grad = False
            regu_loss += torch.norm(para_cov-I, p="fro")
            num_param += 1
    return regu_weight*regu_loss/num_param
