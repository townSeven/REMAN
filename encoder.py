import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from parse_args import args
from torchvision import models
from utils import GeographicAdjacencyCalculator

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


class Encoder(nn.Module):
    def __init__(self, poi_dim, satellite_dim, input_dim, NO_Graphormer, spatial_alpha):
        super(Encoder, self).__init__()
        self.input_dim = input_dim
        self.densePOI2 = nn.Linear(poi_dim, input_dim)          # 26 --> 180
        self.denseSatellite3 = nn.Linear(satellite_dim, input_dim)  # 512 --> 180

        self.encoderPOI = Graphormer(input_dim, NO_Graphormer, args.NO_head, args.dropout, spatial_alpha)
        self.encoderSatellite = Graphormer(input_dim, NO_Graphormer, args.NO_head, args.dropout, spatial_alpha)
        self.encoderMob = Graphormer(input_dim, NO_Graphormer, args.NO_head, args.dropout, spatial_alpha)

        self.activation = F.relu
        self.dropout = nn.Dropout(0.1)

        self.geo_calculator = GeographicAdjacencyCalculator(
            distance_type='manhattan',  
            normalization='gaussian',   
            threshold=10.0
        )

        if args.region_file_path:
            file_path = args.data_path + args.region_file_path
            print(f"Loading region file from: {file_path}")
            self.adjacency_matrix = self.geo_calculator.compute_adjacency_matrix(file_path)
            self.adjacency_matrix = torch.tensor(self.adjacency_matrix, dtype=torch.float32)
        else:
            self.adjacency_matrix = None

    def get_adjacency_matrix(self):
        """get adjacency matrix"""
        if self.adjacency_matrix is not None:
            device = next(self.parameters()).device
            return self.adjacency_matrix.to(device)
        else:
            device = next(self.parameters()).device
            num_regions = 180 
            return torch.eye(num_regions, device=device)

    def computeA(self, x, mode):
        if mode == 'cos':
            if x.dim() == 3:
                x = x.squeeze(0)

            a = F.normalize(x, p=2, dim=1)
            b = F.normalize(x.T, p=2, dim=0)
            A = torch.mm(a, b)
            A = (A + 1) / 2
        if mode == 'kernel':
            x = torch.nn.functional.normalize(x, p=1.0, dim=1)
            a = x.unsqueeze(1)
            A = torch.exp(-torch.sum(((a - x.unsqueeze(0)) ** 2) * 1000, dim=2))

        if mode == 'knn':
            if x.dim() == 3:
                x = x.squeeze(0)

            dis2 = (-2 * x.mm(x.t())) + torch.sum(torch.square(x), axis=1, keepdim=True) + torch.sum(
                torch.square(x.t()), axis=0, keepdim=True)
            A = torch.zeros(dis2.shape).cuda()
            A[(torch.arange(len(dis2)).unsqueeze(1), torch.topk(dis2, 20, largest=False).indices)] = 1  # Top-k
            A = A.detach()
        if mode=='sigmod':

            A=1/(1+torch.exp(-torch.mm(x,x.T)))

        return A
    
    def forward(self, x):
        poi_emb, satellite_emb, mob_emb = x
        adj_matrix = self.get_adjacency_matrix()

        Alist = []

        ### 计算 knn 图
        poi_A = self.computeA(poi_emb, 'knn')
        satellite_A = self.computeA(satellite_emb, 'knn')
        mob_A = self.computeA(mob_emb, 'knn')
        Alist.append(poi_A)
        Alist.append(satellite_A)
        Alist.append(mob_A)

        poi_emb = self.dropout(self.activation(self.densePOI2(poi_emb)))                # (180,180)
        satellite_emb = self.dropout(self.activation(self.denseSatellite3(satellite_emb)))    # (180,180)

        poi_emb = self.encoderPOI(poi_emb, adj_matrix)
        satellite_emb = self.encoderSatellite(satellite_emb, adj_matrix)
        mob_emb = self.encoderMob(mob_emb, adj_matrix)

        return poi_emb, satellite_emb, mob_emb, Alist
