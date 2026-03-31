'''
* @name: mul.py
* @description: Multi-task and Ultra-modality Learning.
'''

import torch
from torch import nn
from .daul import Transformer
from .bert import BertTextEncoder


class MUL(nn.Module):
    def __init__(self, args):
        super(MUL, self).__init__()

        self.token_len = args.token_len

        self.h_hyper = nn.Parameter(torch.ones(1, args.token_len, args.token_dim))

        self.bertmodel = BertTextEncoder(use_finetune=True, transformers='bert', pretrained=args.bert_pretrained)

        self.proj_l = nn.Linear(args.l_input_dim, args.l_proj_dst_dim)
        self.proj_v = nn.Linear(args.v_input_dim, args.v_proj_dst_dim)
        self.proj_a = nn.Linear(args.a_input_dim, args.a_proj_dst_dim)


        '''single modality label prediction and embedding begin'''
        self.encode_t = Transformer(num_frames=args.l_input_length, save_hidden=False, token_len=args.token_len + 2, dim=args.proj_input_dim,
                                    depth=args.proj_depth, heads=args.proj_heads,
                                    mlp_dim=args.proj_mlp_dim)
        self.encode_v = Transformer(num_frames=args.v_input_length, save_hidden=False, token_len=args.token_len + 2, dim=args.proj_input_dim,
                                    depth=args.proj_depth, heads=args.proj_heads,
                                    mlp_dim=args.proj_mlp_dim)
        self.encode_a = Transformer(num_frames=args.a_input_length, save_hidden=False, token_len=args.token_len + 2, dim=args.proj_input_dim,
                                    depth=args.proj_depth, heads=args.proj_heads,
                                    mlp_dim=args.proj_mlp_dim)

        self.pred_t = nn.Sequential(
            nn.Linear(args.proj_input_dim, 64),
            nn.LayerNorm(64),  # 添加归一化层
            nn.GELU(),
            nn.Linear(64, 1)
        )
        self.pred_v = nn.Sequential(
            nn.Linear(args.proj_input_dim, 64),
            nn.LayerNorm(64),  # 添加归一化层
            nn.GELU(),
            nn.Linear(64, 1)
        )
        self.pred_a = nn.Sequential(
            nn.Linear(args.proj_input_dim, 64),
            nn.LayerNorm(64),  # 添加归一化层
            nn.GELU(),
            nn.Linear(64, 1)
        )
        '''single modality label prediction and embedding end'''

        '''single modality score prediction begin'''
        self.pred_score_t = nn.Sequential(
            nn.Linear(args.proj_input_dim, 64),
            nn.LayerNorm(64),  # 添加归一化层
            nn.GELU(),
            nn.Linear(64, 1),
            nn.GELU(),
        )
        self.pred_score_v = nn.Sequential(
            nn.Linear(args.proj_input_dim, 64),
            nn.LayerNorm(64),  # 添加归一化层
            nn.GELU(),
            nn.Linear(64, 1),
            nn.GELU(),
        )
        self.pred_score_a = nn.Sequential(
            nn.Linear(args.proj_input_dim, 64),
            nn.LayerNorm(64),  # 添加归一化层
            nn.GELU(),
            nn.Linear(64, 1),
            nn.GELU(),
        )
        '''domain modality score prediction end'''


    def forward(self, x_text, x_visual, x_audio, label):
        x_text = self.bertmodel(x_text)

        x_text = self.proj_l(x_text)
        x_visual = self.proj_v(x_visual)
        x_audio = self.proj_a(x_audio)

        # 进行单一模态embedding
        x_text = self.encode_t(x_text)
        x_visual = self.encode_v(x_visual)
        x_audio = self.encode_a(x_audio)

        # 进行单一模态标签预测
        t_pred = self.pred_t(x_text[:, 0])
        v_pred = self.pred_v(x_visual[:, 0])
        a_pred = self.pred_a(x_audio[:, 0])

        # 进行单一模态情感得分预测
        t_pred_score = self.pred_score_t(x_text[:, 1])
        v_pred_score = self.pred_score_v(x_visual[:, 1])
        a_pred_score = self.pred_score_a(x_audio[:, 1])

        # 进行embedding，每个模态都在前面增加了8个新token，最后只取这新的8个token作为特征表示
        h_t = x_text[:, 2:2 + self.token_len]  # [b, 8, 256] H1_l
        h_v = x_visual[:, 2:2 + self.token_len]  # [b, 8, 256] H1_v
        h_a = x_audio[:, 2:2 + self.token_len]  # [b, 8, 256] H1_a

        # 用Unimodal Sentiment Score Prediction进行Dynamic Multimodal Fusion(Dynamic Route Transformer)
        # 训练阶段，用计算得到的senti_ratio
        pred = {'T': t_pred, 'V': v_pred, 'A': a_pred}
        # h_fea = {'T': h_t, 'V': h_v, 'A': h_a}

        # senti_ratio(3, b, 1, 1)
        if label is not None:
            senti_ratio = calculate_ratio_senti(pred, label, k=0.1)
            # print('After calculate_ratio_senti:', any(torch.isnan(senti_ratio[m]).any() for m in ['T', 'V', 'A']))
            for m in ['T', 'V', 'A']:
                senti_ratio[m] = senti_ratio[m].unsqueeze(-1)
        # 测试阶段，用预测得到的senti_ratio
        else:
            senti_ratio = {'T': t_pred_score, 'V': v_pred_score, 'A': a_pred_score}
            for m in ['T', 'V', 'A']:
                senti_ratio[m] = senti_ratio[m].unsqueeze(-1)

        return t_pred, v_pred, a_pred, t_pred_score, v_pred_score, a_pred_score, senti_ratio, h_t, h_v, h_a


def calculate_ratio_senti(pred, label, k=2.):
    ratio = {}

    for m in ['T', 'V', 'A']:
        pred[m] = torch.exp(-1 * k * torch.pow(torch.abs(pred[m] - label), 2))

    # 进行归一化
    for m in ['T', 'V', 'A']:
        ratio[m] = pred[m] / (pred['T'] + pred['V'] + pred['A'])

    return ratio
