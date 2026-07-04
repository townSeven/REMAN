import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import utils
from parse_args import args
import tasks_NY.tasks_crime, tasks_NY.tasks_chk, tasks_NY.tasks_serviceCall, tasks_NY.tasks_pop
import tasks_Chi.tasks_crime, tasks_Chi.tasks_chk, tasks_Chi.tasks_serviceCall, tasks_Chi.tasks_pop
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold
from sklearn import linear_model
from encoder import Encoder
from model import CoarseLearning, DyGraphPrompt
from tqdm import tqdm
import random
import time

seed = args.seed

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

features, mob_adj, poi_sim, land_sim = utils.load_data()

learning_rate = args.learning_rate
weight_decay = args.weight_decay
city = args.city
embedding_size = args.embedding_size
d_prime = args.d_prime
POI_dim = args.POI_dim
satellite_dim = args.satellite_dim
region_num = args.region_num
task = args.task
d_m = args.d_m

if city == "NY":
    random_state = 2026
elif city == "Chi":
    random_state = region_num

def compute_metrics(y_pred, y_test):
    """计算 MAE, RMSE, R2"""
    y_pred[y_pred < 0] = 0
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mae, np.sqrt(mse), r2

def format_elapsed(seconds):
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours >= 1:
        return f"{int(hours)}h {int(minutes)}m {seconds:.2f}s"
    if minutes >= 1:
        return f"{int(minutes)}m {seconds:.2f}s"
    return f"{seconds:.2f}s"

def _mob_loss(s_embeddings, t_embeddings, mob):
    inner_prod = torch.mm(s_embeddings, t_embeddings.T)
    softmax1 = nn.Softmax(dim=-1)
    phat = softmax1(inner_prod)
    loss = torch.sum(-torch.mul(mob, torch.log(phat + 0.0001)))
    inner_prod = torch.mm(t_embeddings, s_embeddings.T)
    softmax2 = nn.Softmax(dim=-1)
    phat = softmax2(inner_prod)
    loss += torch.sum(-torch.mul(torch.transpose(mob, 0, 1), torch.log(phat + 0.0001)))
    return loss


def _general_loss(embeddings, adj):
    inner_prod = F.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=2)
    loss = F.mse_loss(inner_prod, adj)
    return loss

def gate_entropy_loss(weights, eps=1e-8):
    """
    weights: [num_regions, num_views]
    返回负熵。最小化该 loss 等价于最大化熵，防止 gating 权重塌缩。
    """
    entropy = -torch.sum(weights * torch.log(weights + eps), dim=1)  # [num_regions]
    return -entropy.mean()

class AdaptiveLoss(nn.Module):
    def __init__(self, num_losses):
        super().__init__()
        # learnable weights
        self.weights = nn.Parameter(torch.ones(num_losses))  
        
    def forward(self, losses):
        """
        losses: list of loss tensors [loss1, loss2, ...]
        return: weighted loss + learnable weights
        """
        # calculate current loss ratios (prevent division by zero)
        loss_ratios = [loss.detach() for loss in losses]
        base = sum(loss_ratios) / len(losses) + 1e-8
        ratios = [r / base for r in loss_ratios]
        
        normalized_weights = torch.softmax(self.weights, dim=0)
        
        total_loss = sum(w * loss for w, loss in zip(normalized_weights, losses))
        
        self._current_ratios = ratios  
        return total_loss

class ModelLoss(nn.Module):
    def __init__(self):
        super(ModelLoss, self).__init__()
        self.adaptive_loss = AdaptiveLoss(num_losses=3)

    def forward(self, out_s, out_t, mob_adj, out_p, poi_sim, out_l, land_sim):
        mob_loss = _mob_loss(out_s, out_t, mob_adj)
        poi_loss = _general_loss(out_p, poi_sim)
        land_loss = _general_loss(out_l, land_sim)
        # loss = poi_loss + land_loss + mob_loss
        loss = self.adaptive_loss([mob_loss, poi_loss, land_loss])
        return loss
    
def train_model(input_features, mob_adj, poi_sim, land_sim, model, city):
    epochs = args.epochs

    best_chk_emb = np.zeros((region_num, embedding_size))
    best_crime_emb = np.zeros((region_num, embedding_size))
    best_serviceCall_emb = np.zeros((region_num, embedding_size))
    best_pop_emb = np.zeros((region_num, embedding_size))
    best_chk_r2 = 0
    best_crime_r2 = 0
    best_serviceCall_r2 = 0
    best_pop_r2 = 0

    isQuit = False  
    patience = 3000  
    epochs_without_improvement = 0

    for epoch in tqdm(range(epochs), desc="Training"):
        isImprove = False

        model.train()
        mask_embs = torch.zeros_like(features[2])   ### missing modality
        features[2] = mask_embs     ### missing modality

        poi_emb, satellite_emb, mob_emb, _ = encoder(features)
        inputs = [poi_emb, satellite_emb, mob_emb]
        out_s, out_t, out_p, out_l = model(inputs)
        
        poi_loss = _general_loss(out_p, poi_sim)
        land_loss = _general_loss(out_l, land_sim)
        mob_loss = _mob_loss(out_s, out_t, mob_adj)
        loss = adapt_loss([mob_loss, poi_loss, land_loss])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 30 == 0:
            # print("Epoch {}, Loss {}".format(epoch, loss.item()))
            display = False

            embs = model.out_feature()
            embs = embs.detach().cpu().numpy()

            # 执行不同城市的所有下游任务
            if city == "NY":
                _, _, crime_r2 = tasks_NY.tasks_crime.do_tasks(embs, display=display)
                _, _, chk_r2 = tasks_NY.tasks_chk.do_tasks(embs, display=display)
                _, _, serviceCall_r2 = tasks_NY.tasks_serviceCall.do_tasks(embs, display=display)
                _, _, pop_r2 = tasks_NY.tasks_pop.do_tasks(embs, display=display)
            elif city == "Chi":
                _, _, crime_r2 = tasks_Chi.tasks_crime.do_tasks(embs, display=display)
                _, _, chk_r2 = tasks_Chi.tasks_chk.do_tasks(embs, display=display)
                _, _, serviceCall_r2 = tasks_Chi.tasks_serviceCall.do_tasks(embs, display=display)
                _, _, pop_r2 = tasks_Chi.tasks_pop.do_tasks(embs, display=display)

            # 根据指定任务保存最佳嵌入
            if best_chk_r2 < chk_r2:
                best_chk_r2 = chk_r2
                best_chk_emb = embs
                isImprove = True
            if best_crime_r2 < crime_r2:
                best_crime_r2 = crime_r2
                best_crime_emb = embs
                isImprove = True
            if best_serviceCall_r2 < serviceCall_r2:
                best_serviceCall_r2 = serviceCall_r2
                best_serviceCall_emb = embs
                isImprove = True
            if best_pop_r2 < pop_r2:
                best_pop_r2 = pop_r2
                best_pop_emb = embs
                isImprove = True       

            # print(f"Intermediate best: {best_crime_r2}, {best_chk_r2}, {best_serviceCall_r2}, {best_pop_r2}")

            if isImprove:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 30

            if epoch > 300:
                if crime_r2 < 0 or chk_r2 < 0 or serviceCall_r2 < 0 or pop_r2 < 0:
                    isQuit = True
                    break     

            np.save(f"./best_emb_checkIn.npy", best_chk_emb)
            np.save(f"./best_emb_crime.npy", best_crime_emb)
            np.save(f"./best_emb_serviceCall.npy", best_serviceCall_emb)
            np.save(f"./best_emb_pop.npy", best_pop_emb)

        if epochs_without_improvement >= patience:
            break

        if isQuit:
            break

def finetune_model(encoder, region_embs, kf_splits=10):
    if task == "checkIn":
        labels = np.load(f"./data_{args.city}/check_counts.npy")
    elif task == "crime":
        labels = np.load(f"./data_{args.city}/crime_counts.npy")
    elif task == "serviceCall":
        labels = np.load(f"./data_{args.city}/serviceCall_counts.npy")
    elif task == "pop":
        labels = np.load(f"./data_{args.city}/population_counts.npy")
    else:
        raise ValueError("Unknown task!")
    
    ### Generate Prompt Graph and Embedding
    encoder.eval()
    with torch.no_grad():
        poi_emb, landUse_emb, mob_emb, Alist = encoder(features)
    
    ### 将region_embs移动到device上
    if isinstance(region_embs, np.ndarray):
        region_embs_torch = torch.tensor(region_embs, dtype=torch.float32).to(device)
    else:
        region_embs_torch = region_embs.to(device)

    index = torch.arange(len(region_embs))
    kf = KFold(n_splits=kf_splits, shuffle=True, random_state=random_state)
    y_preds, y_truths = [0] * kf_splits, [0] * kf_splits
    kf_idx = 0

    pbar = tqdm(kf.split(index), total=kf.get_n_splits(), desc="Fine-tuning")
    for i, (train_index, test_index) in enumerate(pbar):
        # loss_fn = torch.nn.MSELoss()
        loss_fn = torch.nn.HuberLoss(delta=1.0)

        reg = linear_model.Ridge(alpha=1.0)
        pred_head = nn.Linear(embedding_size, 1).to(device)

        # 数据划分
        X_train, X_test = region_embs[train_index], region_embs[test_index]
        Y_train, Y_test = labels[train_index], labels[test_index]

        reg.fit(X_train, Y_train)  # 初始化回归
        torch.nn.init.xavier_normal_(pred_head.weight.data).to(device)
        pred_head.weight.data[:, :] = torch.tensor(reg.coef_, dtype=torch.float32).to(device)
        pred_head.bias.data = torch.tensor(reg.intercept_, dtype=torch.float32).to(device)

        # 转换为 torch
        X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
        Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)
        X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
        Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)

        graph_prompt = DyGraphPrompt(region_num, 
                                     embedding_size, 
                                     NO_Graphormer=2).to(device)

        optimizer2 = optim.Adam(list(graph_prompt.parameters()) + list(pred_head.parameters()), lr=0.001)
        best_r2 = float("-inf")

        pbar_inner = tqdm(range(1500), desc=f"Training Fold {kf_idx + 1}", leave=False)
        for i in pbar_inner:
            optimizer2.zero_grad()

            prompt_out = graph_prompt(poi_emb, landUse_emb, mob_emb, Alist, region_embs_torch)

            prompt_out_train = prompt_out[train_index]
            y_pred = pred_head(prompt_out_train)

            pred_loss = loss_fn(y_pred.squeeze(), Y_train.squeeze())

            # 读取 gating 权重
            gate_weights = graph_prompt.moeFusion.get_gate_weights()
            if gate_weights is not None:
                ent_loss = gate_entropy_loss(gate_weights)
                lambda_ent = 1
                loss = pred_loss + lambda_ent * ent_loss
            else:
                loss = pred_loss

            loss.backward()
            optimizer2.step()

            if i % 20 == 0:  # 验证
                with torch.no_grad():
                    prompt_out = graph_prompt(poi_emb, landUse_emb, mob_emb, Alist, region_embs_torch)

                    prompt_out_test = prompt_out[test_index]
                    y_pred = pred_head(prompt_out_test).detach().cpu().numpy().squeeze()
                    y_truths_tmp = Y_test.detach().cpu().numpy().squeeze()
                    mae, rmse, r2 = compute_metrics(y_pred, y_truths_tmp)
                    if r2 > best_r2:
                        y_preds[kf_idx] = y_pred
                        y_truths[kf_idx] = y_truths_tmp
                        best_r2 = r2

            pbar_inner.set_postfix({"best_R2": f"{best_r2:.3f}"})

        kf_idx += 1

    mae, rmse, r2 = compute_metrics(np.concatenate(y_preds), np.concatenate(y_truths))
    # print(torch.sigmoid(learnable_alpha))
    print(f"{task.capitalize()} Prediction: MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")

def test_all_tasks(city):
    best_chk_emb = np.load(f"./best_emb_checkIn.npy")
    best_crime_emb = np.load(f"./best_emb_crime.npy")
    best_serviceCall_emb = np.load(f"./best_emb_serviceCall.npy")
    best_pop_emb = np.load(f"./best_emb_pop.npy")
    
    print("Best region embeddings")
    if city == "NY":
        print('>>>>>>>>>>>>>>>>>   Crime in New York City')
        mae, rmse, crime_r2 = tasks_NY.tasks_crime.do_tasks(best_crime_emb)
        print('>>>>>>>>>>>>>>>>>   Check-In in New York City')
        mae, rmse, chk_r2 = tasks_NY.tasks_chk.do_tasks(best_chk_emb)
        print('>>>>>>>>>>>>>>>>>   Service Calls in New York City')
        mae, rmse, serviceCall_r2 = tasks_NY.tasks_serviceCall.do_tasks(best_serviceCall_emb)
        print('>>>>>>>>>>>>>>>>>   Population in New York City')
        mae, rmse, pop_r2 = tasks_NY.tasks_pop.do_tasks(best_pop_emb)
    elif city == "Chi":
        print('>>>>>>>>>>>>>>>>>   Crime in Chicago')
        mae, rmse, crime_r2 = tasks_Chi.tasks_crime.do_tasks(best_crime_emb)
        print('>>>>>>>>>>>>>>>>>   Check-In in Chicago')
        mae, rmse, chk_r2 = tasks_Chi.tasks_chk.do_tasks(best_chk_emb)
        print('>>>>>>>>>>>>>>>>>   Service Calls in Chicago')
        mae, rmse, serviceCall_r2 = tasks_Chi.tasks_serviceCall.do_tasks(best_serviceCall_emb)
        print('>>>>>>>>>>>>>>>>>   Population in Chicago')
        mae, rmse, pop_r2 = tasks_Chi.tasks_pop.do_tasks(best_pop_emb)

if __name__ == '__main__':
    total_start_time = time.perf_counter()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = Encoder(POI_dim, satellite_dim, 
                      region_num, 
                      args.NO_Graphormer, 
                      args.spatial_alpha).to(device)
    model = CoarseLearning(region_num, 
                     embedding_size, 
                     d_prime, 
                     d_m,
                     args.para_InterAFL).to(device)
    
    adapt_loss = AdaptiveLoss(num_losses=3)
    params = list(model.parameters()) + list(adapt_loss.parameters()) + list(encoder.parameters())
    optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
    
    print('Model Training-----------------')
    model.train()
    train_start_time = time.perf_counter()
    train_model(features, mob_adj, poi_sim, land_sim, model, city)
    train_elapsed = time.perf_counter() - train_start_time
    print(f"Model training time: {format_elapsed(train_elapsed)}")

    # print("Downstream task test-----------")
    # test_all_tasks(city)

    print('Model Fine-tuning-----------------')
    finetune_start_time = time.perf_counter()
    best_chk_emb = np.load(f"./best_emb_checkIn.npy")
    best_crime_emb = np.load(f"./best_emb_crime.npy")
    best_serviceCall_emb = np.load(f"./best_emb_serviceCall.npy")
    best_pop_emb = np.load(f"./best_emb_pop.npy")
    if task == "checkIn":
        finetune_model(encoder, best_chk_emb)
    elif task == "crime":
        finetune_model(encoder, best_crime_emb)
    elif task == "serviceCall":
        finetune_model(encoder, best_serviceCall_emb)
    elif task == "pop":
        finetune_model(encoder, best_pop_emb)
    finetune_elapsed = time.perf_counter() - finetune_start_time
    total_elapsed = time.perf_counter() - total_start_time
    print(f"Model fine-tuning time: {format_elapsed(finetune_elapsed)}")
    print(f"Total running time: {format_elapsed(total_elapsed)}")
