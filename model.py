import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from parse_args import args


class DeepFc(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DeepFc, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.Linear(input_dim * 2, input_dim * 2),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),
            nn.Linear(input_dim * 2, output_dim),
            nn.LeakyReLU(negative_slope=0.3, inplace=True), )

        self.output = None

    def forward(self, x):
        output = self.model(x)
        self.output = output
        return output

    def out_feature(self):
        return self.output


class RegionFusionBlock(nn.Module):

    def __init__(self, input_dim, nhead, dropout, dim_feedforward=2048):
        super(RegionFusionBlock, self).__init__()
        self.self_attn = nn.MultiheadAttention(input_dim, nhead, dropout=dropout, batch_first=True, bias=True)
        self.dropout = nn.Dropout(dropout)

        self.linear1 = nn.Linear(input_dim, dim_feedforward, )
        self.linear2 = nn.Linear(dim_feedforward, input_dim)

        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = F.relu

    def forward(self, src):
        src2, _ = self.self_attn(src, src, src, )

        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

class RegionFusion(nn.Module):
    def __init__(self, input_dim):
        super(RegionFusion, self).__init__()
        self.input_dim = input_dim
        self.num_block = args.NO_RegionFusion
        NO_head = args.NO_head
        dropout = args.dropout

        self.blocks = nn.ModuleList(
            [RegionFusionBlock(input_dim=input_dim, nhead=NO_head, dropout=dropout) for _ in range(self.num_block)])

        self.fc = DeepFc(input_dim, input_dim)

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        out = out.squeeze()
        out = self.fc(out)
        return out

class ViewFusion(nn.Module):
    def __init__(self, emb_dim, out_dim):
        super(ViewFusion, self).__init__()
        self.W = nn.Conv1d(emb_dim, out_dim, kernel_size=1, bias=False)
        self.f1 = nn.Conv1d(out_dim, 1, kernel_size=1)
        self.f2 = nn.Conv1d(out_dim, 1, kernel_size=1)
        self.act = nn.LeakyReLU(negative_slope=0.3, inplace=True)

    def forward(self, src):
        seq_fts = self.W(src)
        f_1 = self.f1(seq_fts)
        f_2 = self.f2(seq_fts)
        logits = f_1 + f_2.transpose(1, 2)
        coefs = torch.mean(self.act(logits), dim=-1)
        coefs = torch.mean(coefs, dim=0)
        coefs = F.softmax(coefs, dim=-1)
        return coefs

class GraphormerBlock(nn.Module):
    def __init__(self, input_dim, nhead, dropout, dim_feedforward=2048, spatial_alpha=0.5):
        super(GraphormerBlock, self).__init__()
        
        # 空间编码层
        self.spatial_encoding = nn.Linear(1, 1)
        self.centrality_proj = nn.Linear(1, input_dim)  # 中心性投影
        self.spatial_alpha = nn.Parameter(torch.tensor(spatial_alpha))  # 中心性注意力偏置强度
        
        # 多头注意力
        self.self_attn = nn.MultiheadAttention(input_dim, nhead, dropout=dropout, batch_first=True)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, input_dim)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, adj_matrix=None):
        '''
        Input:
            src: [batch_size, num_regions, input_dim] 区域特征
            adj_matrix: [num_regions, num_regions] 邻接矩阵
        Output:
            out: [batch_size, num_regions, input_dim]
        '''
        if adj_matrix is not None:
            ### 空间编码（可选）
            adj_encoded = self.spatial_encoding(adj_matrix.unsqueeze(-1))  # [N,N,1]
            spatial_bias = adj_encoded.squeeze(-1)

            ### 节点中心性特征（加权度/强度）
            deg = adj_matrix.sum(-1, keepdim=True)                         # [N,1]
            deg = deg / (deg.max() + 1e-6)
            cent_feat = self.centrality_proj(deg)                           # [N,D]
            if src.dim() == 3:
                cent_feat = cent_feat.unsqueeze(0)                          # [1,N,D]
            src = src + cent_feat                                           # 节点级注入

            ### 注意力偏置
            attn_bias = self.spatial_alpha * spatial_bias                      # [N,N]
        else:
            attn_bias = None
        
        # 自注意力
        src = self.norm1(src)
        attn_output, _ = self.self_attn(src, src, src, attn_mask=attn_bias)
        src = src + self.dropout(attn_output)
        
        # 前馈网络
        src = self.norm2(src)
        ffn_output = self.ffn(src)
        src = src + self.dropout(ffn_output)
        
        return src

class Graphormer(nn.Module):
    def __init__(self, input_dim, num_graphormer, no_head, dropout, spatial_alpha):
        super(Graphormer, self).__init__()
        self.input_dim = input_dim
        self.num_block = num_graphormer
        NO_head = no_head
        dropout = dropout

        # 多个GraphormerBlock
        self.blocks = nn.ModuleList([
            GraphormerBlock(input_dim=input_dim, nhead=NO_head, dropout=dropout, spatial_alpha=spatial_alpha) 
            for _ in range(self.num_block)
        ])

        # 输出层
        self.fc = DeepFc(input_dim, input_dim)

    def forward(self, x, adj_matrix=None):
        """
        Input:
            x: [batch_size, num_regions, input_dim] 区域特征
            adj_matrix: [num_regions, num_regions] 邻接矩阵

        Output:
            out: [num_regions, input_dim] 
        """
        out = x
        
        # 依次通过每个GraphormerBlock
        for block in self.blocks:
            out = block(out, adj_matrix)
        
        # 移除batch维度（如果存在）
        if out.dim() == 3 and out.size(0) == 1:
            out = out.squeeze(0)  # [1, num_regions, input_dim] -> [num_regions, input_dim]
        
        # 通过输出层
        out = self.fc(out)
        
        return out  # [num_regions, input_dim]

class interAFL_Block(nn.Module):

    def __init__(self, d_model, S):
        super(interAFL_Block, self).__init__()
        self.mk = nn.Linear(d_model, S, bias=False)
        self.mv = nn.Linear(S, d_model, bias=False)
        self.softmax = nn.Softmax(dim=1)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, queries):
        attn = self.mk(queries)
        attn = self.softmax(attn)
        attn = attn / torch.sum(attn, dim=2, keepdim=True)
        out = self.mv(attn)

        return out

class interAFL(nn.Module):
    def __init__(self, input_dim, d_m):
        super(interAFL, self).__init__()
        self.input_dim = input_dim
        self.num_block = args.NO_InterAFL

        self.blocks = nn.ModuleList(
            [interAFL_Block(input_dim, d_m) for _ in range(self.num_block)])

        self.fc = DeepFc(input_dim, input_dim)

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        out = out.squeeze()
        out = self.fc(out)
        return out

class Gating(nn.Module):
    def __init__(self, cat_input_dim, num_experts, dropout_rate=0.1):
        super(Gating, self).__init__()

        ### 输入为多视图拼接时
        self.layer1 = nn.Linear(cat_input_dim, 256)
        self.dropout1 = nn.Dropout(dropout_rate)

        self.layer2 = nn.Linear(256, 512)
        self.leaky_relu1 = nn.LeakyReLU()
        self.dropout2 = nn.Dropout(dropout_rate)

        self.layer3 = nn.Linear(512, 256)
        self.leaky_relu2 = nn.LeakyReLU()
        self.dropout3 = nn.Dropout(dropout_rate)

        self.layer4 = nn.Linear(256, num_experts)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = self.dropout1(x)

        x = self.layer2(x)
        x = self.leaky_relu1(x)
        x = self.dropout2(x)

        x = self.layer3(x)
        x = self.leaky_relu2(x)
        x = self.dropout3(x)

        logits = torch.softmax(self.layer4(x), dim=1)
       
        return logits

class MoE(nn.Module):
    def __init__(self, input_dim, num_experts):
        super(MoE, self).__init__()
        self.gating = Gating(input_dim*3, num_experts)

        # 新增：用于缓存每个区域的 gating 权重
        # shape: [num_regions, num_experts]
        self.last_weights = None

    def forward(self, x, A_list):
        
        weights = self.gating(x)

        # 新增：保存未 expand 前的原始 gating 权重
        self.last_weights = weights.detach()
        
        outputs = torch.stack(A_list, dim=2)
        weights = weights.unsqueeze(1).expand_as(outputs)
        
        res = torch.sum(outputs * weights, dim=2)
        
        return res
    
    # 新增：对外提供读取接口
    def get_gate_weights(self):
        if self.last_weights is None:
            return None
        return self.last_weights


class CoarseLearning(nn.Module):
    def __init__(self, input_dim, output_dim, d_prime, d_m, para):
        super(CoarseLearning, self).__init__()
        
        self.regionFusionLayer = RegionFusion(input_dim)

        self.interViewEncoder = interAFL(input_dim, d_m)
        self.para1 = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True) 
        self.para1.data.fill_(para)
        self.para2 = torch.nn.Parameter(torch.FloatTensor(1), requires_grad=True) 
        self.para2.data.fill_(1 - para)

        self.fc = DeepFc(input_dim, output_dim)
        self.viewFusionLayer = ViewFusion(input_dim, d_prime)

        
        self.decoder_s = nn.Linear(output_dim, output_dim)  #
        self.decoder_t = nn.Linear(output_dim, output_dim)
        self.decoder_p = nn.Linear(output_dim, output_dim)  #
        self.decoder_sa = nn.Linear(output_dim, output_dim)
        self.feature = None

    def forward(self, x):        
        poi_emb, satellite_emb, mob_emb = x
        out = torch.stack([poi_emb, satellite_emb, mob_emb])

        intra_view_embs = out
        out = out.transpose(0, 1)
        out = self.interViewEncoder(out)
        out = out.transpose(0, 1)
        p1 = self.para1 / (self.para1 + self.para2)
        p2 = self.para2 / (self.para1 + self.para2)
        out = out * p2 + intra_view_embs * p1   # (3, 180, 180)
        # ---------------------------------------------

        out1 = out.transpose(0, 2)
        coef = self.viewFusionLayer(out1)
        temp_out = coef[0] * out[0] + coef[1] * out[1] + coef[2] * out[2]
        
        # temp_out = self.moeFusion(out)
        # --------------------------------------------------

        temp_out = temp_out[np.newaxis]
        temp_out = self.regionFusionLayer(temp_out)     # (180, 180)
        out = self.fc(temp_out)     # (180,180) --> (180,144)

        self.feature = out

        out_s = self.decoder_s(out)  # source embedding of regions
        out_t = self.decoder_t(out)  # destination embedding of regions
        out_p = self.decoder_p(out)  # poi embedding of regions
        out_sa = self.decoder_sa(out)  # satellite embedding of regions
        return out_s, out_t, out_p, out_sa


    def out_feature(self):
        return self.feature
    
class DyGraphPrompt(nn.Module):
    def __init__(self, input_dim, output_dim, NO_Graphormer):
        super(DyGraphPrompt, self).__init__()

        self.moeFusion = MoE(input_dim, num_experts=3)
        self.graphFusion = Graphormer(output_dim,
                                      NO_Graphormer, 
                                      args.NO_head, 
                                      args.dropout, 
                                      spatial_alpha=0.5)
        
    # def computegcn(self, z, Af):
    #     D = torch.sum(Af, dim=1)
    #     D = 1 / D
    #     D = torch.sqrt(D)
    #     D = torch.diag(D)
    #     ATi = torch.matmul(torch.matmul(D, Af), D)
    #     z_refine = torch.matmul(ATi, torch.matmul(ATi, z))

    #     return z_refine, ATi

    def forward(self, poi_emb, satellite_emb, mob_emb, Alist, region_embs):
        view_embs = []
        # mask_embs = torch.zeros_like(poi_emb)   ### missing modality 
        # mask_A = torch.zeros_like(Alist[0])     ### missing modality 

        ### Concatenate
        view_embs.append(poi_emb)
        view_embs.append(satellite_emb)
        view_embs.append(mob_emb)
        # view_embs[0] = mask_embs
        common_view = torch.cat(view_embs, 1)

        ### Graph-level Fusion -------------------------------------------
        ### GraphFusion
        # Alist[0] = mask_A       ### missing modality 
        fusion_graph = self.moeFusion(common_view, Alist)

        prompt_out = self.graphFusion(region_embs, fusion_graph)
        # prompt_out, _ = self.computegcn(region_embs, fusion_graph)
        # gf_out = self.graphFusion(common_view, fusion_graph)
        # gf_out = self.gf_fc(gf_out)
        # ----------------------------------------------------------------

        return prompt_out