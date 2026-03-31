'''
* @name: ucl.py
* @description: Ultra-modality Contrastive Learning.
'''

import torch
from torch import nn

# CPC 模块：用于对比学习 (Contrastive Predictive Coding)
class CPC(nn.Module):
    def __init__(self, x_size, y_size):
        super().__init__()
        self.x_size = x_size
        self.y_size = y_size

    def forward(self, x, y):
        # 对x和y进行按维度-2（时间或序列维度）求平均
        x = torch.mean(x, dim=-2)
        y = torch.mean(y, dim=-2)
        x_pred = y

        # normalize to unit sphere
        # 归一化，使其单位范数
        x_pred = x_pred / x_pred.norm(dim=1, keepdim=True)
        x = x / x.norm(dim=1, keepdim=True)

        # 正样本与负样本的计算
        # x*x_pred = (b, dim), sum(x*x_pred, -1) = (b,)
        pos = torch.sum(x*x_pred, dim=-1)   # bs，点积计算正样本对（即同一样本的x[i] 和 y[i]）相似度，两个模态的余弦相似性
        # matmul(x, x_pred.t()) = (b, b), logsumexp(torch.matmul(x, x_pred.t()), dim=-1) = (b,)
        neg = torch.logsumexp(torch.matmul(x, x_pred.t()), dim=-1)   # bs，正负样本对（即同一样本的x[i] 和 y[i]和不同样本的x[i] 和 y[j]）相似度计算（softmax）
        # 对比损失，NCE = -(正样本 - 负样本)的平均
        nce = -(pos - neg).mean()
        return nce