import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.exceptions import UndefinedMetricWarning, ConvergenceWarning
import warnings
import hdbscan
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
import random
from tqdm import tqdm
import jieba  # 用于中文分词（情感词典分析）

# 忽略无关警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==== 1. 路径和硬件设置 ====
bert_model_path = r"/data/coding/bert_models/chinese_roberta_wwm_large_ext_L-24_H-1024_A-16"  # 本地预训练模型路径
data_path = r"/data/coding/48小时巨作清明上河图馒_评论.csv"    # 评论数据文件路径
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==== 2. 数据加载与清洗 ====
df = pd.read_csv(data_path, encoding="utf-8")
df = df.rename(columns={'评论内容': 'text', '评论时间': 'time'})
df = df.dropna(subset=['text', 'time']).reset_index(drop=True)
df['text'] = df['text'].astype(str)
df['time'] = pd.to_datetime(df['time'])
df['date'] = df['time'].dt.date  # 提取日期

# ==== 3. 加载本地BERT模型 ====
tokenizer = AutoTokenizer.from_pretrained(bert_model_path)
bert = AutoModel.from_pretrained(bert_model_path).to(device)
bert.eval()  # 设置eval模式（停用dropout等）
# 冻结BERT所有参数，使其在后续训练中不更新
for param in bert.parameters():
    param.requires_grad = False

# ==== 4. BERT编码：提取CLS句向量 ====
def bert_embed(texts, batch_size=32, max_length=128):
    """将文本列表编码为BERT [CLS] 向量"""
    texts = [str(x) for x in texts]
    embeddings_list = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="BERT句向量生成"):
            batch_texts = texts[i:i+batch_size]
            enc = tokenizer(batch_texts, padding=True, truncation=True,
                            max_length=max_length, return_tensors='pt').to(device)
            outputs = bert(**enc)
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # 提取 [CLS] token 向量
            embeddings_list.append(cls_emb)
    return np.vstack(embeddings_list)

embeddings = bert_embed(df['text'].tolist())

# ==== 5. HDBSCAN 聚类生成伪标签 ====
n_clusters_target = 3  # 目标情感类别数：负面、中性、正面
hdbscan_cluster = hdbscan.HDBSCAN(min_cluster_size=10, metric='euclidean')
labels = hdbscan_cluster.fit_predict(embeddings)
df['cluster'] = labels  # 聚类簇编号

# 处理噪音点 (-1)
df['cluster'] = np.where(df['cluster'] == -1, '未分类', df['cluster'])

# 计算聚类数
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)  # 排除噪音点
print(f"HDBSCAN 聚类完毕，共得到{n_clusters}个簇。")

# ==== 6. 进行t-SNE 2D可视化 ====
tsne = TSNE(n_components=2, random_state=42)
tsne_results = tsne.fit_transform(embeddings)

# 使用plotly进行交互式可视化
import plotly.express as px
tsne_df = pd.DataFrame(tsne_results, columns=["TSNE1", "TSNE2"])
tsne_df['Cluster'] = df['cluster']
fig = px.scatter(tsne_df, x="TSNE1", y="TSNE2", color="Cluster", title="t-SNE 聚类可视化")
fig.show()

# ==== 7. 基线模型对比实验 ====
# 7.1 TF-IDF + SVM 基线模型
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
svm_clf = LinearSVC(max_iter=10000)
svm_clf.fit(X_train_tfidf, y_train)
svm_val_preds = svm_clf.predict(X_val_tfidf)
svm_acc = accuracy_score(y_val, svm_val_preds)
svm_prec = precision_score(y_val, svm_val_preds, average="macro", zero_division=0)
svm_rec = recall_score(y_val, svm_val_preds, average="macro", zero_division=0)
svm_f1 = f1_score(y_val, svm_val_preds, average="macro")
print(f"SVM Baseline - 验证集准确率: {svm_acc:.4f}, 精准率: {svm_prec:.4f}, 召回率: {svm_rec:.4f}, F1: {svm_f1:.4f}")
print("SVM Baseline 验证集分类报告:")
print(classification_report(y_val, svm_val_preds, target_names=[sentiment_label_map_cn[x] for x in sorted(set(y_val))], zero_division=0))

# 7.2 冻结BERT + 全连接层 基线模型
class BertClassifier(nn.Module):
    def __init__(self, bert_model, num_classes):
        super().__init__()
        self.bert = bert_model  # 使用传入的BERT模型
        # 冻结BERT参数，不参与训练
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert.eval()  # 设置BERT为eval模式
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)
    def forward(self, input_ids, attention_mask):
        # BERT前向传播不计算梯度
        with torch.no_grad():
            outputs = self.bert(input_ids, attention_mask=attention_mask).last_hidden_state
            cls_emb = outputs[:, 0, :]  # [CLS]向量
        logits = self.fc(self.dropout(cls_emb))
        return logits

model_baseline = BertClassifier(bert, num_classes=n_clusters).to(device)
optimizer_base = torch.optim.AdamW(model_baseline.parameters(), lr=2e-5)
criterion = nn.CrossEntropyLoss()

best_base_val_acc = 0.0
for epoch in range(5):  # 训练5个epoch
    model_baseline.train()
    train_preds = []
    train_truths = []
    total_loss = 0.0
    for batch in tqdm(train_loader, desc=f"Baseline BERT Epoch {epoch+1} Training"):
        input_ids, masks, labels = [x.to(device) for x in batch]
        optimizer_base.zero_grad()
        logits = model_baseline(input_ids, masks)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer_base.step()
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        train_preds.extend(preds.cpu().numpy())
        train_truths.extend(labels.cpu().numpy())
    avg_train_loss = total_loss / len(train_loader)
    train_acc = accuracy_score(train_truths, train_preds)
    train_f1 = f1_score(train_truths, train_preds, average="macro", zero_division=0)
    # 验证
    model_baseline.eval()
    val_preds = []
    val_truths = []
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            input_ids, masks, labels = [x.to(device) for x in batch]
            logits = model_baseline(input_ids, masks)
            loss = criterion(logits, labels)
            val_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_truths.extend(labels.cpu().numpy())
    avg_val_loss = val_loss / len(val_loader)
    val_acc = accuracy_score(val_truths, val_preds)
    val_f1_score = f1_score(val_truths, val_preds, average="macro", zero_division=0)
    print(f"Epoch {epoch+1}: Baseline BERT - 训练Loss: {avg_train_loss:.4f}, 验证Loss: {avg_val_loss:.4f}, 验证Acc: {val_acc:.4f}, 验证F1: {val_f1_score:.4f}")
    # 保存验证集上表现最好的模型参数
    if val_acc > best_base_val_acc:
        best_base_val_acc = val_acc
        torch.save(model_baseline.state_dict(), "best_bert_baseline_model.pth")

# 加载最佳Baseline BERT模型并在验证集上输出分类报告
model_baseline.load_state_dict(torch.load("best_bert_baseline_model.pth"))
model_baseline.eval()
all_val_preds = []
all_val_truths = []
with torch.no_grad():
    for batch in val_loader:
        input_ids, masks, labels = [x.to(device) for x in batch]
        logits = model_baseline(input_ids, masks)
        preds = torch.argmax(logits, dim=1)
        all_val_preds.extend(preds.cpu().numpy())
        all_val_truths.extend(labels.cpu().numpy())
print("Baseline BERT 验证集分类报告:")
print(classification_report(all_val_truths, all_val_preds, target_names=[sentiment_label_map_cn[x] for x in sorted(set(all_val_truths))], zero_division=0))
# ==== 8. 定义优化进度条以及BERT+BiLSTM模型超参数优化 ====
from scipy.stats import uniform
from sklearn.metrics import f1_score

# 将超参数优化过程放入tqdm进度条
def optimize_hyperparameters(train_loader, val_loader, model_class, tokenizer, epochs=5):
    """优化模型的超参数，并使用进度条显示"""
    best_score = 0
    best_params = None
    
    # 超参数搜索范围
    param_dist = {
        'learning_rate': uniform(1e-6, 1e-4),  # 学习率
        'dropout': uniform(0.0, 0.5),  # dropout率
        'hidden_dim': uniform(100, 1000)  # 隐藏层维度
    }
    
    # 使用随机搜索进行超参数优化
    for _ in tqdm(range(20), desc="超参数优化中"):
        lr = param_dist['learning_rate'].rvs()
        dropout = param_dist['dropout'].rvs()
        hidden_dim = int(param_dist['hidden_dim'].rvs())

        model = model_class(bert, hidden_dim=hidden_dim, num_classes=n_clusters, dropout_rate=dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for input_ids, masks, labels in train_loader:
                input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(input_ids, masks)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
        
        # 计算验证集上的F1 Score
        model.eval()
        val_preds, val_truths = [], []
        with torch.no_grad():
            for input_ids, masks, labels in val_loader:
                input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
                logits = model(input_ids, masks)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_truths.extend(labels.cpu().numpy())

        score = f1_score(val_truths, val_preds, average='macro', zero_division=0)
        if score > best_score:
            best_score = score
            best_params = (lr, dropout, hidden_dim)

    return best_params, best_score

best_params, best_score = optimize_hyperparameters(train_loader, val_loader, BertLSTMClassifier, tokenizer)
print(f"Best Hyperparameters: {best_params} with F1 Score: {best_score}")

# ==== 9. 训练优化后的BERT+BiLSTM模型并输出验证集分类报告 ====
model_opt = BertLSTMClassifier(bert, hidden_dim=best_params[2], num_classes=n_clusters, dropout_rate=best_params[1]).to(device)
optimizer_opt = torch.optim.AdamW(model_opt.parameters(), lr=best_params[0])
criterion = nn.CrossEntropyLoss()
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "train_precision": [], "val_precision": [], "train_recall": [], "val_recall": [], "train_f1": [], "val_f1": []}
best_val_acc = 0.0

for epoch in range(10):
    # 训练阶段
    model_opt.train()
    total_loss = 0.0
    train_preds, train_truths = [], []
    for input_ids, masks, labels in tqdm(train_loader, desc=f"Epoch {epoch+1} Training"):
        input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
        optimizer_opt.zero_grad()
        logits = model_opt(input_ids, masks)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer_opt.step()
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        train_preds.extend(preds.cpu().numpy())
        train_truths.extend(labels.cpu().numpy())
    avg_train_loss = total_loss / len(train_loader)
    train_acc = accuracy_score(train_truths, train_preds)
    train_prec = precision_score(train_truths, train_preds, average="macro", zero_division=0)
    train_rec = recall_score(train_truths, train_preds, average="macro", zero_division=0)
    train_f1 = f1_score(train_truths, train_preds, average="macro", zero_division=0)
    # 验证阶段
    model_opt.eval()
    val_loss = 0.0
    val_preds, val_truths = [], []
    with torch.no_grad():
        for input_ids, masks, labels in tqdm(val_loader, desc=f"Epoch {epoch+1} Validation"):
            input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
            logits = model_opt(input_ids, masks)
            loss = criterion(logits, labels)
            val_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_truths.extend(labels.cpu().numpy())
    avg_val_loss = val_loss / len(val_loader)
    val_acc = accuracy_score(val_truths, val_preds)
    val_prec = precision_score(val_truths, val_preds, average="macro", zero_division=0)
    val_rec = recall_score(val_truths, val_preds, average="macro", zero_division=0)
    val_f1 = f1_score(val_truths, val_preds, average="macro", zero_division=0)
    history["train_loss"].append(avg_train_loss); history["val_loss"].append(avg_val_loss)
    history["train_acc"].append(train_acc); history["val_acc"].append(val_acc)
    history["train_precision"].append(train_prec); history["val_precision"].append(val_prec)
    history["train_recall"].append(train_rec); history["val_recall"].append(val_rec)
    history["train_f1"].append(train_f1); history["val_f1"].append(val_f1)
    print(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f}, Val Loss {avg_val_loss:.4f}, Val Acc {val_acc:.4f}, Val F1 {val_f1:.4f}")
    # 保存当前最佳模型参数（根据验证Acc）
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model_opt.state_dict(), "best_bert_lstm_model_opt.pth")

# 加载最佳优化模型并输出验证集性能
model_opt.load_state_dict(torch.load("best_bert_lstm_model_opt.pth"))
model_opt.eval()
final_val_preds, final_val_truths = [], []
with torch.no_grad():
    for batch in val_loader:
        input_ids, masks, labels = [x.to(device) for x in batch]
        logits = model_opt(input_ids, masks)
        preds = torch.argmax(logits, dim=1)
        final_val_preds.extend(preds.cpu().numpy())
        final_val_truths.extend(labels.cpu().numpy())
final_acc = accuracy_score(final_val_truths, final_val_preds)
final_prec = precision_score(final_val_truths, final_val_preds, average='macro', zero_division=0)
final_rec = recall_score(final_val_truths, final_val_preds, average='macro', zero_division=0)
final_f1 = f1_score(final_val_truths, final_val_preds, average='macro', zero_division=0)
print(f"优化后BERT+BiLSTM模型验证集 - 准确率: {final_acc:.4f}, 精准率: {final_prec:.4f}, 召回率: {final_rec:.4f}, F1: {final_f1:.4f}")
print("优化后 BERT+BiLSTM 模型 验证集分类报告:")
print(classification_report(final_val_truths, final_val_preds, target_names=[sentiment_label_map_cn[x] for x in sorted(set(final_val_truths))], zero_division=0))

# 优化后模型的验证集混淆矩阵
cm_final = confusion_matrix(final_val_truths, final_val_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_final, annot=True, fmt="d", cmap="Blues",
            xticklabels=[sentiment_label_map_cn[x] for x in sorted(set(final_val_truths))],
            yticklabels=[sentiment_label_map_cn[x] for x in sorted(set(final_val_truths))],
            linewidths=0.5, linecolor='#f7f7f7', cbar=False)
plt.xlabel("Predicted", fontproperties=myfont); plt.ylabel("True", fontproperties=myfont)
plt.title("优化BERT+BiLSTM 验证集混淆矩阵", fontproperties=myfont)
plt.tight_layout(); plt.savefig("val_confusion_matrix_final.png", bbox_inches='tight'); plt.show()



# ==== 12. 使用RFO算法优化BERT+BiLSTM超参数 ====
print("\n================= 超参数优化 (RFO) =================")
# 将随机数种子固定，以保证每次评估的一致性
random.seed(42); np.random.seed(42); torch.manual_seed(42)

# 定义适应度函数：给定参数数组（log10_lr, dropout, log2_hidden），返回BERT+BiLSTM模型在验证集上的macro F1
def bert_lstm_macro_f1(params):
    log10_lr, dropout, log2_hidden = params
    lr = 10 ** log10_lr
    hidden_dim = int(round(2 ** log2_hidden))
    dropout_rate = dropout
    # 初始化一个BERT+BiLSTM模型使用指定的超参数
    model_temp = BertLSTMClassifier(bert, hidden_dim=hidden_dim, num_classes=n_clusters, bidirectional=True, dropout_rate=dropout_rate).to(device)
    optimizer_temp = torch.optim.AdamW(model_temp.parameters(), lr=lr)
    criterion_temp = nn.CrossEntropyLoss()
    # 仅训练若干个epoch以评估当前超参数的效果
    model_temp.train()
    for ep in range(3):
        for input_ids, masks, labels in train_loader:
            input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
            optimizer_temp.zero_grad()
            logits = model_temp(input_ids, masks)
            loss = criterion_temp(logits, labels)
            loss.backward()
            optimizer_temp.step()
    # 验证集评估当前模型
    model_temp.eval()
    val_preds_temp, val_truths_temp = [], []
    with torch.no_grad():
        for input_ids, masks, labels in val_loader:
            input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
            logits = model_temp(input_ids, masks)
            preds = torch.argmax(logits, dim=1)
            val_preds_temp.extend(preds.cpu().numpy())
            val_truths_temp.extend(labels.cpu().numpy())
    f1 = f1_score(val_truths_temp, val_preds_temp, average='macro', zero_division=0)
    return f1

# RFO算法参数设置
pop_size = 6         # 种群数量
max_iter = 20        # 最大迭代次数
alpha_initial = 0.8  # 全局探索步长初始值
beta = 0.2           # 繁殖扰动幅度

# 定义每个参数的范围：log10学习率[-6, -4]，dropout[0, 0.5]，log2隐藏维度[6, 8]
bounds = np.array([[-6.0, -4.0], [0.0, 0.5], [6.0, 8.0]])
# 初始化种群
population = np.empty((pop_size, 3))
population[:, 0] = np.random.uniform(bounds[0, 0], bounds[0, 1], size=pop_size)   # log10_lr
population[:, 1] = np.random.uniform(bounds[1, 0], bounds[1, 1], size=pop_size)   # dropout
population[:, 2] = np.random.uniform(bounds[2, 0], bounds[2, 1], size=pop_size)   # log2_hidden

# 评估初始种群适应度
fitness = np.array([bert_lstm_macro_f1(ind) for ind in population])
best_idx = fitness.argmax()
best_sol = population[best_idx].copy()
best_score = fitness[best_idx]
# 打印初始最佳个体的信息
best_lr = 10 ** best_sol[0]
best_drop = best_sol[1]
best_hidden = int(round(2 ** best_sol[2]))
print(f"初始最佳超参数: lr={best_lr:.2e}, dropout={best_drop:.3f}, hidden_dim={best_hidden}, 验证集F1={best_score:.4f}")

# 迭代优化
for iteration in range(1, max_iter + 1):
    alpha = alpha_initial * (1 - iteration / max_iter)  # 随迭代降低全局步长
    new_population = population.copy()
    # 狐狸种群行为更新
    for i in range(pop_size):
        if i == best_idx:
            continue  # 保留当前最优个体
        # 全局搜索：远离当前最优解的方向移动
        direction = np.sign(population[i] - best_sol)  # 相对最优的方向
        step = alpha * np.random.rand()               # 随机步长系数
        new_population[i] = population[i] + step * direction
        # 局部搜索：在当前位置附近增加小扰动
        new_population[i] += np.random.normal(0, 0.1, size=3)
        # 边界检查并裁剪到允许范围
        new_population[i, 0] = np.clip(new_population[i, 0], bounds[0, 0], bounds[0, 1])
        new_population[i, 1] = np.clip(new_population[i, 1], bounds[1, 0], bounds[1, 1])
        new_population[i, 2] = np.clip(new_population[i, 2], bounds[2, 0], bounds[2, 1])
    # 评估新种群适应度
    new_fitness = np.array([bert_lstm_macro_f1(ind) for ind in new_population])
    # 更新全局最优
    new_best_idx = new_fitness.argmax()
    new_best_sol = new_population[new_best_idx].copy()
    new_best_score = new_fitness[new_best_idx]
    if new_best_score > best_score:
        best_score = new_best_score
        best_sol = new_best_sol.copy()
    # 繁殖机制：最优个体繁殖替换最差个体
    worst_idx = new_fitness.argmin()
    if worst_idx != new_best_idx:
        new_population[worst_idx] = best_sol + np.random.normal(0, beta, size=3)
        # 裁剪越界的值
        new_population[worst_idx, 0] = np.clip(new_population[worst_idx, 0], bounds[0, 0], bounds[0, 1])
        new_population[worst_idx, 1] = np.clip(new_population[worst_idx, 1], bounds[1, 0], bounds[1, 1])
        new_population[worst_idx, 2] = np.clip(new_population[worst_idx, 2], bounds[2, 0], bounds[2, 1])
        # 重新评估替换后的个体适应度
        new_fitness[worst_idx] = bert_lstm_macro_f1(new_population[worst_idx])
        # 更新全局最优（如有提升）
        if new_fitness[worst_idx] > best_score:
            best_score = new_fitness[worst_idx]
            best_sol = new_population[worst_idx].copy()
            new_best_idx = worst_idx
    # 准备进入下次迭代
    population = new_population
    fitness = new_fitness
    best_idx = fitness.argmax()
    # 打印当前迭代的最优结果
    best_lr = 10 ** best_sol[0]
    best_drop = best_sol[1]
    best_hidden = int(round(2 ** best_sol[2]))
    print(f"迭代{iteration}: 当前最佳 lr={best_lr:.2e}, dropout={best_drop:.3f}, hidden_dim={best_hidden}, F1={best_score:.4f}")

# 输出RFO优化后的最终最佳超参数
best_lr = 10 ** best_sol[0]
best_drop = best_sol[1]
best_hidden = int(round(2 ** best_sol[2]))
print(f"\nRFO优化完成！最优超参数: lr={best_lr:.2e}, dropout={best_drop:.3f}, hidden_dim={best_hidden}, 在验证集上Macro F1={best_score:.4f}")

# 使用找到的最佳超参数训练最终BERT+BiLSTM模型
model_opt = BertLSTMClassifier(bert, hidden_dim=best_hidden, num_classes=n_clusters, bidirectional=True, dropout_rate=best_drop).to(device)
optimizer_opt = torch.optim.AdamW(model_opt.parameters(), lr=best_lr)
criterion = nn.CrossEntropyLoss()
best_opt_val_acc = 0.0

for epoch in range(10):
    model_opt.train()
    for input_ids, masks, labels in train_loader:
        input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
        optimizer_opt.zero_grad()
        logits = model_opt(input_ids, masks)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer_opt.step()
    # 验证当前epoch
    model_opt.eval()
    val_preds_opt, val_truths_opt = [], []
    with torch.no_grad():
        for input_ids, masks, labels in val_loader:
            input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
            logits = model_opt(input_ids, masks)
            preds = torch.argmax(logits, dim=1)
            val_preds_opt.extend(preds.cpu().numpy())
            val_truths_opt.extend(labels.cpu().numpy())
    val_acc_opt = accuracy_score(val_truths_opt, val_preds_opt)
    if val_acc_opt > best_opt_val_acc:
        best_opt_val_acc = val_acc_opt
        torch.save(model_opt.state_dict(), "best_bert_lstm_model_opt.pth")

# 加载最佳优化模型并输出验证集性能
model_opt.load_state_dict(torch.load("best_bert_lstm_model_opt.pth"))
model_opt.eval()
final_val_preds, final_val_truths = [], []
with torch.no_grad():
    for batch in val_loader:
        input_ids, masks, labels = [x.to(device) for x in batch]
        logits = model_opt(input_ids, masks)
        preds = torch.argmax(logits, dim=1)
        final_val_preds.extend(preds.cpu().numpy())
        final_val_truths.extend(labels.cpu().numpy())
final_acc = accuracy_score(final_val_truths, final_val_preds)
final_prec = precision_score(final_val_truths, final_val_preds, average='macro', zero_division=0)
final_rec = recall_score(final_val_truths, final_val_preds, average='macro', zero_division=0)
final_f1 = f1_score(final_val_truths, final_val_preds, average='macro', zero_division=0)
print(f"优化后BERT+BiLSTM模型验证集 - 准确率: {final_acc:.4f}, 精准率: {final_prec:.4f}, 召回率: {final_rec:.4f}, F1: {final_f1:.4f}")
print("优化后 BERT+BiLSTM 模型 验证集分类报告:")
print(classification_report(final_val_truths, final_val_preds, target_names=[sentiment_label_map_cn[x] for x in sorted(set(final_val_truths))], zero_division=0))

# 优化后模型的验证集混淆矩阵
cm_final = confusion_matrix(final_val_truths, final_val_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_final, annot=True, fmt="d", cmap="Blues",
            xticklabels=[sentiment_label_map_cn[x] for x in sorted(set(final_val_truths))],
            yticklabels=[sentiment_label_map_cn[x] for x in sorted(set(final_val_truths))],
            linewidths=0.5, linecolor='#f7f7f7', cbar=False)
plt.xlabel("Predicted", fontproperties=myfont); plt.ylabel("True", fontproperties=myfont)
plt.title("优化BERT+BiLSTM 验证集混淆矩阵", fontproperties=myfont)
plt.tight_layout(); plt.savefig("val_confusion_matrix_final.png", bbox_inches='tight'); plt.show()

# 模型性能对比汇总表格
models = ["TF-IDF+SVM", "冻结BERT+FC", "BERT+BiLSTM(初始)", "BERT+BiLSTM(优化)"]
acc_list = [svm_acc, accuracy_score(all_val_truths, all_val_preds), accuracy_score(init_val_truths, init_val_preds), final_acc]
prec_list = [svm_prec, precision_score(all_val_truths, all_val_preds, average='macro', zero_division=0), precision_score(init_val_truths, init_val_preds, average='macro', zero_division=0), final_prec]
rec_list = [svm_rec, recall_score(all_val_truths, all_val_preds, average='macro', zero_division=0), recall_score(init_val_truths, init_val_preds, average='macro', zero_division=0), final_rec]
f1_list = [svm_f1, f1_score(all_val_truths, all_val_preds, average='macro', zero_division=0), f1_score(init_val_truths, init_val_preds, average='macro', zero_division=0), final_f1]
summary_data = list(zip(models, [f"{x:.4f}" for x in acc_list], [f"{x:.4f}" for x in prec_list], [f"{x:.4f}" for x in rec_list], [f"{x:.4f}" for x in f1_list]))
summary_df = pd.DataFrame(summary_data, columns=["模型", "准确率", "精准率", "召回率", "F1"])
print("\n模型性能对比:")
from tabulate import tabulate
print(tabulate(summary_df.values, headers=summary_df.columns, tablefmt="fancy_grid"))

# 绘制 模型性能对比柱状图 (准确率, 精准率, 召回率, F1)
metrics = ["准确率", "精准率", "召回率", "F1"]
model_names = ["TF-IDF+SVM", "冻结BERT+FC", "BERT+BiLSTM(初始)", "BERT+BiLSTM(优化)"]
model_values = [
    [svm_acc, svm_prec, svm_rec, svm_f1],
    [accuracy_score(all_val_truths, all_val_preds), precision_score(all_val_truths, all_val_preds, average='macro', zero_division=0),
     recall_score(all_val_truths, all_val_preds, average='macro', zero_division=0), f1_score(all_val_truths, all_val_preds, average='macro', zero_division=0)],
    [accuracy_score(init_val_truths, init_val_preds), precision_score(init_val_truths, init_val_preds, average='macro', zero_division=0),
     recall_score(init_val_truths, init_val_preds, average='macro', zero_division=0), f1_score(init_val_truths, init_val_preds, average='macro', zero_division=0)],
    [final_acc, final_prec, final_rec, final_f1]
]
x = np.arange(len(metrics))
bar_width = 0.18
plt.figure(figsize=(8, 5))
for i, vals in enumerate(model_values):
    plt.bar(x + i*bar_width, vals, width=bar_width, label=model_names[i])
plt.xticks(x + 1.5*bar_width, metrics, fontproperties=myfont)
plt.ylabel('分数', fontproperties=myfont); plt.ylim(0, 1.0)
plt.title('不同模型性能指标对比', fontproperties=myfont, fontsize=14)
plt.legend(prop=myfont)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout(); plt.savefig("model_performance_comparison.png", bbox_inches='tight'); plt.show()

# ==== 13. 情感趋势与分布可视化 ====
# 使用最终优化模型预测全量数据情感标签
model_opt.eval()
all_preds = []
with torch.no_grad():
    for input_ids, masks, _ in full_loader:
        input_ids, masks = input_ids.to(device), masks.to(device)
        logits = model_opt(input_ids, masks)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
df['pred_sentiment'] = [sentiment_label_map_cn[p] for p in all_preds]  # 添加最终模型预测的情感列

# 按日期统计每日各情感数量
daily_counts = df.groupby(['date', 'pred_sentiment']).size().unstack(fill_value=0)
plt.figure(figsize=(10, 5))
for i, sentiment in enumerate(daily_counts.columns):
    plt.plot(daily_counts.index, daily_counts[sentiment], marker='o', color=PAPER_COLORS[i % len(PAPER_COLORS)], label=sentiment)
plt.title('每日情感趋势', fontproperties=myfont, fontsize=16)
plt.xlabel('日期', fontproperties=myfont); plt.ylabel('评论数', fontproperties=myfont)
plt.legend(prop=myfont); plt.xticks(rotation=45, fontproperties=myfont); plt.yticks(fontproperties=myfont)
plt.grid(axis='y', linestyle='--', alpha=0.5); plt.tight_layout()
plt.savefig("daily_sentiment_trend.png", bbox_inches='tight')
plt.show()

# 饼图展示总体情感分布
plt.figure(figsize=(5, 5))
sentiment_counts = df['pred_sentiment'].value_counts()
pie_colors = [PAPER_COLORS[i % len(PAPER_COLORS)] for i in range(len(sentiment_counts))]
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=140,
        colors=pie_colors, textprops={'fontsize': 12, 'fontproperties': myfont})
plt.title('总体情感分布', fontproperties=myfont, fontsize=14)
plt.tight_layout(); plt.savefig("sentiment_distribution_pie.png", bbox_inches='tight'); plt.show()

# 每日情感数量热力图
plt.figure(figsize=(10, 5))
sns.heatmap(daily_counts.T, annot=True, fmt='d', cmap='crest', cbar=True, linewidths=0.5,
            annot_kws={"fontsize": 10, "fontproperties": myfont})
plt.title('每日情感数量热力图', fontproperties=myfont, fontsize=14)
plt.xlabel('日期', fontproperties=myfont); plt.ylabel('情感', fontproperties=myfont)
plt.xticks(fontproperties=myfont); plt.yticks(fontproperties=myfont)
plt.tight_layout(); plt.savefig("daily_sentiment_heatmap.png", bbox_inches='tight'); plt.show()

# ==== 14. 主题（聚类）趋势与分布可视化 ====
# 按主题和情感统计每日数量
theme_sentiment = df.groupby(['date', 'cluster', 'pred_sentiment']).size().reset_index(name='count')
pivot_theme = theme_sentiment.pivot_table(index=['date', 'cluster'], columns='pred_sentiment', values='count', fill_value=0).reset_index()
for cluster_id in sorted(df['cluster'].unique()):
    subset = pivot_theme[pivot_theme['cluster'] == cluster_id]
    plt.figure(figsize=(9, 4))
    for i, sentiment in enumerate(sentiment_label_map_cn.values()):
        if sentiment in subset.columns:
            plt.plot(subset['date'], subset[sentiment], marker='o', color=PAPER_COLORS[i % len(PAPER_COLORS)], label=sentiment)
    plt.title(f'主题{cluster_id} - 每日情感趋势', fontproperties=myfont, fontsize=14)
    plt.xlabel('日期', fontproperties=myfont); plt.ylabel('评论数', fontproperties=myfont)
    plt.xticks(rotation=45, fontproperties=myfont); plt.yticks(fontproperties=myfont)
    plt.legend(prop=myfont); plt.grid(axis='y', linestyle='--', alpha=0.5); plt.tight_layout()
    plt.savefig(f"cluster{cluster_id}_daily_sentiment_trend.png", bbox_inches='tight')
    plt.show()

# 主题占比饼图
plt.figure(figsize=(5, 5))
theme_counts = df['cluster'].value_counts().sort_index()
pie_colors2 = [PAPER_COLORS[i % len(PAPER_COLORS)] for i in range(len(theme_counts))]
plt.pie(theme_counts, labels=[f'主题{i}' for i in theme_counts.index], autopct='%1.1f%%', startangle=90,
        colors=pie_colors2, textprops={'fontsize': 12, 'fontproperties': myfont})
plt.title('主题分布占比', fontproperties=myfont, fontsize=14)
plt.tight_layout(); plt.savefig("theme_distribution_pie.png", bbox_inches='tight'); plt.show()

# ==== 15. Prophet主题-情感趋势预测 ====
from prophet import Prophet
predict_days = 14
threshold = 1  # 定义评论数低于此值则视为热度消亡
print("\n========== 主题情感趋势预测 (Prophet) ==========")
now_str = datetime.now().strftime('%Y-%m-%d')
for cluster_id in sorted(df['cluster'].unique()):
    for sentiment in sentiment_label_map_cn.values():
        ts = df[(df['cluster'] == cluster_id) & (df['pred_sentiment'] == sentiment)].groupby('date').size()
        if len(ts) < 4:
            # 数据太少，不足以预测
            continue
        prophet_df = pd.DataFrame({'ds': ts.index, 'y': ts.values})
        m = Prophet(daily_seasonality=False, yearly_seasonality=False, weekly_seasonality=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(prophet_df)  # 拟合模型
        future = m.make_future_dataframe(periods=predict_days)
        forecast = m.predict(future)
        forecast_tail = forecast[-predict_days:][['ds', 'yhat']]
        below_threshold = forecast_tail[forecast_tail['yhat'] < threshold]
        if not below_threshold.empty:
            predicted_date = below_threshold.iloc[0]['ds'].date()
            days_left = (predicted_date - ts.index.max()).days
            print(f"当前日期：{now_str}")
            print(f"主题{cluster_id} - {sentiment}：预计还将持续 {days_left} 天（Prophet预测评论热度将降至阈值以下）")
            print(f"    (热度预计持续到：{predicted_date})")
        else:
            print(f"当前日期：{now_str}")
            print(f"主题{cluster_id} - {sentiment}：未来{predict_days}天内预计仍有活跃 (评论趋势未降至阈值)")
        # 绘制历史与预测趋势图
        plt.figure(figsize=(8, 3))
        plt.plot(ts.index, ts.values, 'o-', color=PAPER_COLORS[0], label='历史数据')
        plt.plot(forecast['ds'], forecast['yhat'], '-', color=PAPER_COLORS[1], label='Prophet预测')
        plt.axhline(threshold, color=PAPER_COLORS[4], ls='--', label='消亡阈值')
        plt.title(f"主题{cluster_id} - {sentiment} 未来{predict_days}天趋势预测", fontproperties=myfont, fontsize=12)
        plt.xlabel('日期', fontproperties=myfont); plt.ylabel('评论数', fontproperties=myfont)
        plt.xticks(rotation=45, fontproperties=myfont); plt.yticks(fontproperties=myfont)
        plt.legend(prop=myfont); plt.tight_layout()
        plt.savefig(f"prophet_cluster{cluster_id}_{sentiment}_trend.png", bbox_inches='tight')
        plt.show()

# ==== 16. 舆情危害检测与预警分析 ====
print("\n================= 舆情危害检测与预警分析 =================")
# 风险评估参数
RISK_THRESHOLD = 0.6    # 负面评论占比高的阈值
GROWTH_RATIO = 2.0      # 负面评论激增倍数阈值
DANGER_WORDS = ['投诉', '举报', '诈骗', '死亡', '维权', '曝光', '事故', '罢工', '抗议', '打人', '退货', '差评']
summary_rows = []

def calc_risk_score(sub_df):
    """计算单个主题的风险得分"""
    total = len(sub_df)
    neg_count = (sub_df['pred_sentiment'] == '负面').sum()
    neg_ratio = neg_count / total if total > 0 else 0.0
    sensitive = any(any(word in text for word in DANGER_WORDS) for text in sub_df['text'])
    neg_daily = sub_df[sub_df['pred_sentiment'] == '负面'].groupby('date').size()
    neg_growth = 1.0
    if len(neg_daily) > 1:
        neg_growth = (neg_daily.iloc[-1] / (neg_daily[:-1].mean() + 1e-6))
    score = 0.0
    score += neg_ratio * 0.6
    score += (1.0 if sensitive else 0.0) * 0.3
    score += min(neg_growth/5.0, 1.0) * 0.1  # 负面增长相对5倍及以上记满0.1分
    return score, neg_ratio, sensitive, neg_growth

from sklearn.metrics.pairwise import euclidean_distances
from collections import Counter
from tabulate import tabulate

for c in sorted(df['cluster'].unique()):
    sub = df[df['cluster'] == c]
    risk_score, neg_ratio, sensitive, neg_growth = calc_risk_score(sub)
    # 统计高频词（取Top8）
    all_words = []
    for text in sub['text']:
        all_words += [w for w in jieba.lcut(str(text)) if len(w) > 1]
    keywords = [w for w, _ in Counter(all_words).most_common(8)]
    # 选取代表句（距离聚类中心最近的两条评论）
    cluster_indices = np.where(df['cluster'] == c)[0]
    cluster_vecs = embeddings[cluster_indices]
    center_vec = kmeans.cluster_centers_[c] if 'kmeans' in locals() else cluster_vecs.mean(axis=0)
    dists = euclidean_distances(cluster_vecs, [center_vec]).reshape(-1)
    rep_idx = np.argsort(dists)[:2]  # 距离中心最近的两个评论索引
    representatives = [sub['text'].iloc[idx] for idx in rep_idx]
    # 确定风险级别和原因
    level = '高危' if risk_score > 0.7 else ('中等' if risk_score > 0.4 else '正常')
    reasons = []
    if neg_ratio > RISK_THRESHOLD: reasons.append('负面占比高')
    if sensitive: reasons.append('敏感词命中')
    if neg_growth > GROWTH_RATIO: reasons.append('负面激增')
    if not reasons: reasons.append('无异常')
    summary_rows.append([
        f"主题{c}", '、'.join(keywords),
        ' | '.join(representatives),
        f"{neg_ratio:.1%}", f"{neg_growth:.2f}x",
        '是' if sensitive else '否', f"{risk_score:.2f}",
        level, '、'.join(reasons)
    ])

# 打印舆情风险汇总表
headers = ['主题', '高频词', '代表句', '负面占比', '负面增长', '敏感词', '风险得分', '风险级别', '预警原因']
print(tabulate(summary_rows, headers, tablefmt="fancy_grid", showindex=False))
# 保存CSV报告
summary_report_df = pd.DataFrame(summary_rows, columns=headers)
summary_report_df.to_csv("舆情风险分析报告.csv", index=False, encoding='utf-8-sig')

# 导出高危主题的全部评论
for row in summary_rows:
    if row[7] == '高危':
        cid = int(row[0].replace("主题", ""))
        sub = df[df['cluster'] == cid]
        filename = f"高危主题{cid}_全部评论.csv"
        sub.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"高危主题{cid}全部评论已导出: {filename}")
