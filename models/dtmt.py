'''
* @name: dtmt.py
* @description: Dynamic Text-guided and Multi-task Transformer.
'''

import torch
from torch import nn
from .daul import Transformer, CrossTransformer, DyUltraModalityLearningEncoder
from einops import repeat
from .mul import MUL
from .ucl import CPC


# class ASF(nn.Module):
#     def __init__(self, clsNum, hidden_size, beta_shift, dropout_prob, num_head):
#         super(ASF, self).__init__()
#
#         self.TEXT_DIM = 1024
#         self.VISUAL_DIM = 1024
#         self.ACOUSTIC_DIM = 1024
#         self.multihead_attn = nn.MultiheadAttention(self.VISUAL_DIM + self.ACOUSTIC_DIM, num_head)
#
#         self.W_hav = nn.Linear(self.VISUAL_DIM + self.ACOUSTIC_DIM + self.TEXT_DIM, self.TEXT_DIM)
#
#         self.W_av = nn.Linear(self.VISUAL_DIM + self.ACOUSTIC_DIM, self.TEXT_DIM)
#
#         self.beta_shift = beta_shift
#
#         self.LayerNorm = nn.LayerNorm(hidden_size)
#         self.AV_LayerNorm = nn.LayerNorm(self.VISUAL_DIM + self.ACOUSTIC_DIM)
#         self.dropout = nn.Dropout(dropout_prob)
#
#         """Logit"""
#         self.W = nn.Linear(self.TEXT_DIM, clsNum)
#
#
#     def forward(self, text_embedding, visual, acoustic):
#         eps = 1e-6
#         nv_embedd = torch.cat((visual, acoustic), dim=-1)
#         new_nv = self.multihead_attn(nv_embedd, nv_embedd, nv_embedd)[0] + nv_embedd
#
#         av_embedd = self.dropout(self.AV_LayerNorm(new_nv))
#
#         weight_av = F.relu(self.W_hav(torch.cat((av_embedd, text_embedding), dim=-1)))
#
#         h_m = weight_av * self.W_av(av_embedd)
#
#         em_norm = text_embedding.norm(2, dim=-1)
#         hm_norm = h_m.norm(2, dim=-1)
#
#         hm_norm_ones = torch.ones(hm_norm.shape, requires_grad=True).cuda()
#         hm_norm = torch.where(hm_norm == 0, hm_norm_ones, hm_norm)
#
#         thresh_hold = (em_norm / (hm_norm + eps)) * self.beta_shift
#
#         ones = torch.ones(thresh_hold.shape, requires_grad=True).cuda()
#
#         alpha = torch.min(thresh_hold, ones)
#         alpha = alpha.unsqueeze(dim=-1)
#
#         acoustic_vis_embedding = alpha * h_m
#
#         embedding_output = self.dropout(
#             self.LayerNorm(acoustic_vis_embedding + text_embedding)
#         )
#
#         logits = self.W(embedding_output)
#         return logits, embedding_output


# class ASF_Regression(nn.Module):
#     def __init__(self, args, beta_shift, dropout_prob, num_head):
#         super(ASF_Regression, self).__init__()
#
#         # 定义各模态维度（假设输入已对齐维度）
#         self.TEXT_DIM = args.fusion_mlp_dim  # 文本特征维度
#         self.AV_DIM = args.fusion_mlp_dim  # 预融合的视觉-语音特征维度
#
#         # 多头自注意力层（用于增强AV特征）
#         self.multihead_attn = nn.MultiheadAttention(
#             embed_dim=self.AV_DIM,
#             num_heads=num_head,
#             batch_first=True  # 假设输入为 (batch, seq_len, dim)
#         )
#
#         # 特征融合层
#         self.W_hav = nn.Linear(self.AV_DIM + self.TEXT_DIM, self.TEXT_DIM)  # 融合门控
#         self.W_av = nn.Linear(self.AV_DIM, self.TEXT_DIM)  # AV特征投影
#
#         # 超参数
#         self.beta_shift = beta_shift  # 控制模态权重的缩放因子
#
#         # 归一化层
#         self.LayerNorm = nn.LayerNorm(args.fusion_mlp_dim)  # 文本特征归一化
#         self.AV_LayerNorm = nn.LayerNorm(self.AV_DIM)  # AV特征归一化
#         self.dropout = nn.Dropout(dropout_prob)  # 随机失活
#
#         # 回归输出层（替代原分类层）
#         self.regression_head = nn.Sequential(
#             nn.Linear(self.TEXT_DIM, 64),  # 隐藏层
#             nn.ReLU(),
#             nn.Dropout(dropout_prob),
#             nn.Linear(64, 1)  # 输出单个连续值
#         )
#
#     def forward(self, text_embedding, av_embedding):
#         eps = 1e-6  # 防止除零的小常数
#
#         # --- 阶段1：增强AV特征 ---
#         # 对AV特征做自注意力 + 残差连接
#         attn_output, _ = self.multihead_attn(
#             av_embedding, av_embedding, av_embedding
#         )
#         new_av = attn_output + av_embedding
#
#         # 归一化
#         av_embedd = self.dropout(self.AV_LayerNorm(new_av))
#
#         # --- 阶段2：动态融合 ---
#         # 计算AV特征对文本的权重
#         weight_av = F.relu(self.W_hav(torch.cat((av_embedd, text_embedding), dim=-1)))
#
#         # 将AV特征映射到文本空间
#         h_m = weight_av * self.W_av(av_embedd)
#
#         # --- 阶段3：自适应权重 ---
#         # 计算特征范数比
#         em_norm = text_embedding.norm(2, dim=-1, keepdim=True)  # 文本特征范数
#         hm_norm = h_m.norm(2, dim=-1, keepdim=True)  # AV特征范数
#         hm_norm = torch.where(hm_norm == 0, torch.ones_like(hm_norm), hm_norm)  # 防除零
#
#         # 动态权重计算
#         alpha = torch.min(
#             (em_norm / (hm_norm + eps)) * self.beta_shift,
#             torch.ones_like(em_norm)
#         )
#
#         # 加权后的AV特征
#         av_embedding_transformed = alpha * h_m
#
#         # --- 阶段4：残差融合 ---
#         embedding_output = self.dropout(
#             self.LayerNorm(av_embedding_transformed + text_embedding)
#         )
#
#         # --- 回归输出 ---
#         regression_value = self.regression_head(torch.mean(embedding_output, dim=-2))
#
#         return regression_value, embedding_output  # 返回预测值和融合特征


class DTMT(nn.Module):
    def __init__(self, args):
        super(DTMT, self).__init__()

        args = args.model

        # Modality Embedding And Prediction
        self.mul = MUL(args)

        self.h_hyper = nn.Parameter(torch.ones(1, args.token_len, args.token_dim))
        self.l_encoder = Transformer(num_frames=args.token_len, save_hidden=True, token_len=None, dim=args.proj_input_dim, depth=args.AHL_depth-1, heads=args.l_enc_heads, mlp_dim=args.l_enc_mlp_dim)
        self.h_hyper_layer = DyUltraModalityLearningEncoder(dim=args.token_dim, depth=args.AHL_depth, heads=args.ahl_heads, dim_head=args.ahl_dim_head, dropout=args.ahl_droup)
        self.fusion_layer = CrossTransformer(source_num_frames=args.token_len, tgt_num_frames=args.token_len, dim=args.proj_input_dim, depth=args.fusion_layer_depth, heads=args.fusion_heads, mlp_dim=args.fusion_mlp_dim)
        # self.fussion_regression = ASF_Regression(args, 0.3, 0.,8)


        # 对比学习（Contrastive Predictive Coding，CPC）模块，用于跨模态的对比学习
        self.cpc_ft = CPC(x_size=args.token_dim, y_size=args.token_dim)
        self.cpc_fv = CPC(x_size=args.token_dim, y_size=args.token_dim)
        self.cpc_fa = CPC(x_size=args.token_dim, y_size=args.token_dim)

        self.regression_layer = nn.Sequential(
            nn.Linear(args.token_dim, 1)
        )

    def forward(self, x_text, x_visual, x_audio, label):
        # mosi for example
        # x_visual [b, l_v, 20]
        # x_audio [64, l_a, 5]
        # x_text [b, 3, 39]

        t_pred, v_pred, a_pred, t_pred_score, v_pred_score, a_pred_score, senti_ratio, x_text, x_visual, x_audio = self.mul(x_text, x_visual, x_audio, label)

        b = x_text.size(0)

        h_t_list = self.l_encoder(x_text)

        h_hyper = repeat(self.h_hyper, '1 n d -> b n d', b=b)
        h_hyper = self.h_hyper_layer(h_t_list, x_visual, x_audio, h_hyper, senti_ratio)
        feat = self.fusion_layer(h_hyper, h_t_list[-1])
        # output, feat = self.fussion_regression(h_t_list[-1], h_hyper)

        # 对比学习损失计算
        nce_t = self.cpc_ft(x_text, feat)
        nce_v = self.cpc_fv(x_visual, feat)
        nce_a = self.cpc_fa(x_audio, feat)
        nce_loss = nce_t + nce_v + nce_a

        feat = torch.mean(feat, dim=-2)

        output = self.regression_layer(feat)

        # senti_ratio(3, b, 1)
        for m in ['T', 'V', 'A']:
            senti_ratio[m] = senti_ratio[m].squeeze(-1)

        return output, v_pred, a_pred, t_pred, v_pred_score, a_pred_score, t_pred_score, senti_ratio, nce_loss


def build_model(args):
    model = DTMT(args)

    return model



