import os
import pandas as pd
import numpy as np
import random
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from datetime import datetime
import warnings
from sklearn.exceptions import UndefinedMetricWarning, ConvergenceWarning

# 忽略无关警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
import jieba  # 用于中文分词（情感词典分析）

# ========== 科研风格全局设置 ==========
import matplotlib as mpl
PAPER_COLORS = ['#1a4e9a', '#e07a36', '#389e6b', '#ca4040', '#6c4ae0', '#7d7d7d', '#c3ad1a']
mpl.rcParams['axes.edgecolor'] = '#333333'
mpl.rcParams['axes.linewidth'] = 1.2
mpl.rcParams['axes.labelcolor'] = '#222222'
mpl.rcParams['xtick.color'] = '#222222'
mpl.rcParams['ytick.color'] = '#222222'
mpl.rcParams['axes.titleweight'] = 'bold'
mpl.rcParams['axes.titlesize'] = 16
mpl.rcParams['axes.labelsize'] = 14
mpl.rcParams['lines.linewidth'] = 2.2
mpl.rcParams['lines.markersize'] = 7
mpl.rcParams['legend.frameon'] = False
mpl.rcParams['legend.fontsize'] = 12
mpl.rcParams['figure.dpi'] = 120

# 常用中文字体列表
font_candidates = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/arphic/ukai.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
    '/usr/share/fonts/truetype/msyh.ttc',
    'C:\\Windows\\Fonts\\msyh.ttc',
    'C:\\Windows\\Fonts\\simhei.ttf',
    'C:\\Windows\\Fonts\\simsun.ttc',
    '/System/Library/Fonts/STHeiti Medium.ttc',
    '/System/Library/Fonts/PingFang.ttc',
]

myfont = None
def ensure_chinese_font():
    global myfont
    myfont_path = None
    for fp in font_candidates:
        if os.path.exists(fp):
            myfont_path = fp
            break
    if myfont_path is None:
        print("未找到合适的中文字体，尝试自动安装 Noto Sans CJK 和文泉驿字体...")
        if os.name == "posix":
            os.system("apt-get update && apt-get install -y fonts-noto-cjk fonts-wqy-zenhei")
            for fp in font_candidates:
                if os.path.exists(fp):
                    myfont_path = fp
                    print(f"字体 {fp} 安装成功！")
                    break
            if myfont_path is None:
                print("自动安装失败，请手动安装中文字体。")
        else:
            print("自动安装仅支持 Linux 系统，请手动安装中文字体。")
    if myfont_path:
        font_manager.fontManager.addfont(myfont_path)
        myfont = font_manager.FontProperties(fname=myfont_path)
        plt.rcParams['font.family'] = myfont.get_name()
        plt.rcParams['font.sans-serif'] = [myfont.get_name()]
        print(f"已设置字体: {myfont.get_name()} ({myfont_path})")
    else:
        myfont = None
        print("警告：未检测到可用中文字体，中文显示可能会乱码或方框。")
    plt.rcParams['axes.unicode_minus'] = False

ensure_chinese_font()

# ==== 1. 路径和硬件设置 ====
bert_model_path = r"E:\省级文件\chinese_roberta_wwm_large_ext_L-24_H-1024_A-16"  # 本地预训练模型路径
data_path = r"E:\省级文件\bilibili-comment-crawler-master\我把蔡徐坤请来聊了聊新歌_评论.csv"    # 评论数据文件路径
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==== 2. 数据加载与清洗 ====
df = pd.read_csv(data_path, encoding="utf-8")
df = df.rename(columns={'评论内容': 'text', '评论时间': 'time'})
df = df.dropna(subset=['text', 'time']).reset_index(drop=True)
df['text'] = df['text'].astype(str)
df['time'] = pd.to_datetime(df['time'])
df['date'] = df['time'].dt.date  # 提取日期

# ==== 3. 加载本地 BERT 模型 ====
tokenizer = AutoTokenizer.from_pretrained(bert_model_path)
bert = AutoModel.from_pretrained(bert_model_path).to(device)
bert.eval()  # 设置 eval 模式（停用 dropout 等）
#   BERT 所有参数，使其在后续训练中不更新
for param in bert.parameters():
    param.requires_grad = False

# ==== 4. BERT 编码：提取 CLS 句向量 ====
def bert_embed(texts, batch_size=32, max_length=128):
    """将文本列表编码为 BERT [CLS] 向量"""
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

# ==== 5. 无监督聚类生成伪标签：使用 KMeans 聚 3 类 ====
n_clusters_target = 3  # 目标情感类别数：负面、中性、正面
kmeans = KMeans(n_clusters=n_clusters_target, random_state=42)
labels = kmeans.fit_predict(embeddings)
df['cluster'] = labels  # 聚类簇编号

n_clusters = df['cluster'].nunique()
print(f"KMeans 聚类完毕，共得到 {n_clusters} 个簇。")
# 若确实聚成 3 类，则使用情感词典判定每个簇的情感倾向映射，否则直接按簇号映射
if n_clusters == 3:
    # 载入清华大学中文褒贬义词典（正面和负面词汇）
    pos_lexicon_path = r"E:\省级文件\tsinghua_positive_gb.txt"
    neg_lexicon_path = r"E:\省级文件\tsinghua.negative.gb.txt"
    if not os.path.exists(pos_lexicon_path) or not os.path.exists(neg_lexicon_path):
        print("未找到清华情感词典文件，跳过情感词典映射，直接按聚类簇序号赋予情感标签。")
        cluster_label_map = {i: i for i in range(n_clusters)}
        df['label'] = df['cluster'].map(cluster_label_map)
        sentiment_label_map_cn = {0: '负面', 1: '中性', 2: '正面'}
    else:
        # 加载情感词典
        pos_words, neg_words = set(), set()
        try:
            with open(pos_lexicon_path, 'r', encoding='utf-8') as f:
                for line in f:
                    w = line.strip()
                    if w: pos_words.add(w)
        except Exception:
            with open(pos_lexicon_path, 'r', encoding='gbk') as f:
                for line in f:
                    w = line.strip()
                    if w: pos_words.add(w)
        try:
            with open(neg_lexicon_path, 'r', encoding='utf-8') as f:
                for line in f:
                    w = line.strip()
                    if w: neg_words.add(w)
        except Exception:
            with open(neg_lexicon_path, 'r', encoding='gbk') as f:
                for line in f:
                    w = line.strip()
                    if w: neg_words.add(w)
        # 计算每个簇的情感得分（正面词数量 - 负面词数量）
        cluster_sentiments = []
        for c in range(n_clusters):
            texts_c = df[df['cluster'] == c]['text']
            pos_count = 0
            neg_count = 0
            for text in texts_c:
                words = jieba.lcut(str(text))
                for word in words:
                    if word in pos_words:
                        pos_count += 1
                    if word in neg_words:
                        neg_count += 1
            score = (pos_count - neg_count) / (len(texts_c) + 1e-9)
            cluster_sentiments.append((c, score, pos_count, neg_count))
        # 根据情感得分对簇排序
        cluster_sentiments.sort(key=lambda x: x[1])
        neg_cluster = cluster_sentiments[0][0]
        pos_cluster = cluster_sentiments[-1][0]
        neu_cluster = cluster_sentiments[1][0] if n_clusters >= 3 else None
        # 创建簇到情感标签的映射：0=负面, 1=中性, 2=正面
        cluster_label_map = {neg_cluster: 0, pos_cluster: 2}
        if neu_cluster is not None:
            cluster_label_map[neu_cluster] = 1
        # 按该映射转换标签
        df['label'] = df['cluster'].map(cluster_label_map)
        sentiment_label_map_cn = {0: '负面', 1: '中性', 2: '正面'}
else:
    # 非 3 类情感场景，直接按簇编号映射为类别
    cluster_label_map = {i: i for i in range(n_clusters)}
    df['label'] = df['cluster'].map(cluster_label_map)
    sentiment_label_map_cn = {i: f"类{i}" for i in range(n_clusters)}

print(f"情感标签映射: {sentiment_label_map_cn}")

# ==== 6. 划分训练集与验证集 ====
from sklearn.model_selection import train_test_split
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
X_train = train_df['text'].tolist()
y_train = train_df['label'].tolist()
X_val = val_df['text'].tolist()
y_val = val_df['label'].tolist()

# 为 BERT 输入准备 DataLoader
train_encodings = tokenizer(X_train, padding=True, truncation=True, max_length=128, return_tensors='pt')
val_encodings = tokenizer(X_val, padding=True, truncation=True, max_length=128, return_tensors='pt')
train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(y_train))
val_dataset = TensorDataset(val_encodings['input_ids'], val_encodings['attention_mask'], torch.tensor(y_val))
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 准备全量数据集 DataLoader 以便最终预测用
full_encodings = tokenizer(df['text'].tolist(), padding=True, truncation=True, max_length=128, return_tensors='pt')
full_dataset = TensorDataset(full_encodings['input_ids'], full_encodings['attention_mask'], torch.tensor(df['label'].tolist()))
full_loader = DataLoader(full_dataset, batch_size=32)
import spacy
import torch
from torch_geometric.data import Batch

nlp = spacy.load("zh_core_web_trf")

def sentence_to_edge_index(doc, offset):
    edges = []
    for tok in doc:
        if tok.head.i != tok.i:
            edges += [(offset+tok.i, offset+tok.head.i), (offset+tok.head.i, offset+tok.i)]
    if edges:
        return torch.tensor(edges, dtype=torch.long).t().contiguous()
    return torch.empty((2,0), dtype=torch.long)
def collate_fn(batch):
    ids, masks, labels, texts = zip(*batch)
    ids = torch.stack(ids)
    masks = torch.stack(masks)
    labels = torch.tensor(labels)
    edge_list = []
    max_len = ids.size(1)
    
    for i, text in enumerate(texts):
        doc = nlp(text)
        ei = sentence_to_edge_index(doc, offset=i * max_len)
        if ei.numel():
            edge_list.append(ei)
    
    edge_index = torch.cat(edge_list, dim=1) if edge_list else torch.empty((2, 0), dtype=torch.long)
    return ids, masks, labels, texts, edge_index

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

# 7.2 冻结 BERT + 全连接层 基线模型
class BertClassifier(nn.Module):
    def __init__(self, bert_model, num_classes):
        super().__init__()
        self.bert = bert_model  # 使用传入的 BERT 模型
        # 冻结 BERT 参数，不参与训练
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert.eval()  # 设置 BERT 为 eval 模式
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes) 
    def forward(self, input_ids, attention_mask):
        # BERT 前向传播不计算梯度
        with torch.no_grad():
            outputs = self.bert(input_ids, attention_mask=attention_mask).last_hidden_state
            cls_emb = outputs[:, 0, :]
        logits = self.fc(self.dropout(cls_emb))
        return logits

model_baseline = BertClassifier(bert, num_classes=n_clusters).to(device)
optimizer_base = torch.optim.AdamW(model_baseline.parameters(), lr=1e-6, weight_decay=0.01)
class_weights = torch.tensor([1.0, 1.0, 1.0]).to(device)  # 给每个类别的权重设为1
criterion = nn.CrossEntropyLoss(weight=class_weights)  # 在损失函数中使用权重
train_df = train_df.sample(frac=0.5, random_state=42)
best_base_val_acc = 0.0
for epoch in range(15):  # 训练 15 个 epoch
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

# 加载最佳 Baseline BERT 模型并在验证集上输出分类报告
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

# ==== 8. 定义 BERT + BiLSTM 模型 ====
class BertLSTMClassifier(nn.Module):
    def __init__(self, bert_model, hidden_dim=128, num_classes=3, bidirectional=True, dropout_rate=0.3):
        super().__init__()
        self.bert = bert_model  # 使用传入的 BERT 模型
        # 冻结 BERT 参数
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert.eval()
        self.lstm = nn.LSTM(self.bert.config.hidden_size, hidden_dim, batch_first=True, bidirectional=bidirectional)
        fc_input_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, num_classes)
        self.dropout = nn.Dropout(dropout_rate)
    def forward(self, input_ids, attention_mask):
        # 使用 BERT 提取特征（不计算梯度）
        with torch.no_grad():
            bert_out = self.bert(input_ids, attention_mask=attention_mask).last_hidden_state  # (batch, seq_len, hidden)
        lstm_out, (h_n, _) = self.lstm(bert_out)  # 双向 LSTM 输出
        if self.lstm.bidirectional:
            # 拼接正向和反向最后一层隐状态
            hidden = torch.cat((h_n[0], h_n[1]), dim=-1)
        else:
            hidden = h_n[0]
        logits = self.fc(self.dropout(hidden))
        return logits
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
class BertLSTMWithGCN(nn.Module):
    def __init__(self, bert, hidden_dim=256, gcn_hidden=128, num_classes=3):
        super().__init__()
        self.bert = bert
        for p in self.bert.parameters(): p.requires_grad = False  # 冻结BERT参数
        self.lstm = nn.LSTM(self.bert.config.hidden_size, hidden_dim, batch_first=True, bidirectional=True)
        self.gcn1 = GCNConv(self.bert.config.hidden_size, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, gcn_hidden)
        self.fc = nn.Linear(hidden_dim*2 + gcn_hidden, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, input_ids, attention_mask, texts, edge_index):
        with torch.no_grad():  # 冻结BERT的反向传播
            bert_out = self.bert(input_ids, attention_mask=attention_mask).last_hidden_state
        B, L, H = bert_out.shape
        
        # LSTM 分支
        lstm_out, (h_n, _) = self.lstm(bert_out)
        lstm_repr = torch.cat((h_n[0], h_n[1]), dim=-1)
        
        # GCN 分支
        x = bert_out.view(B*L, H)
        if edge_index.numel():
            g = F.relu(self.gcn1(x, edge_index))
            g = F.relu(self.gcn2(g, edge_index))
            cls_gcn = g.view(B, L, -1)[:, 0, :]
        else:
            cls_gcn = x.view(B, L, -1)[:, 0, :]
        
        cat = torch.cat((lstm_repr, cls_gcn), dim=-1)
        return self.fc(self.dropout(cat))

from torch.utils.data import DataLoader, TensorDataset
train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(y_train), X_train)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

model = BertLSTMWithGCN(bert, num_classes=3).to(device)
optim = torch.optim.AdamW(model.parameters(), lr=3e-5)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()
    for ids, masks, labels, texts, edge_index in tqdm(train_loader):
        ids, masks, labels = ids.to(device), masks.to(device), labels.to(device)
        edge_index = edge_index.to(device)
        logits = model(ids, masks, texts, edge_index)
        loss = criterion(logits, labels)
        loss.backward()
        optim.step()
        optim.zero_grad()
from tqdm.auto import tqdm

# 以 BERT+Bilstm+GCN 模型为例，训练循环加入进度条
epochs = 15
best_val_acc = 0.0

# 外层 Epoch 进度条
for epoch in tqdm(range(1, epochs+1), desc="Epochs"):
    # 🔄 训练阶段（带 batch 进度条）
    model.train()
    train_loader_pbar = tqdm(train_loader, desc=f"Train {epoch}", leave=False)
    for input_ids, masks, labels, texts, edge_index in train_loader_pbar:
        input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
        edge_index = edge_index.to(device)
        optimizer.zero_grad()
        logits = model(input_ids, masks, texts, edge_index)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # 更新当前 batch 的后缀信息：Loss 和 Accuracy
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()
        train_loader_pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.3f}")

    # ✅ 验证阶段（可选，显示一次验证完成）
    model.eval()
    val_preds, val_truths = [], []
    with torch.no_grad():
        for input_ids, masks, labels, texts, edge_index in val_loader:  # 可加进度条
            input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
            edge_index = edge_index.to(device)
            logits = model(input_ids, masks, texts, edge_index)
            val_preds.extend(logits.argmax(dim=1).cpu().numpy())
            val_truths.extend(labels.cpu().numpy())

    val_acc = accuracy_score(val_truths, val_preds)
    # 保存信息并在 epoch 进度条显示
    tqdm.write(f"Epoch {epoch} validation accuracy: {val_acc:.4f}")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_model_with_gcn.pth")
from torch_geometric.data import Data, DataLoader as GeometricDataLoader

def build_data_list(token_ids, attn_masks, labels, texts):
    data_list = []
    for ids, mask, label, text in zip(token_ids, attn_masks, labels, texts):
        doc = nlp(text)
        edge_idx = sentence_to_edge_index(doc, offset=0)
        data = Data(
            input_ids=ids,
            attention_mask=mask,
            y=torch.tensor(label, dtype=torch.long),
            edge_index=edge_idx
        )
        data.text = text
        data_list.append(data)
    return data_list

train_data_list = build_data_list(
    train_encodings['input_ids'], train_encodings['attention_mask'], y_train, X_train
)
train_loader = GeometricDataLoader(train_data_list, batch_size=16, shuffle=True)

# ==== 9. 训练 BERT + BiLSTM 模型（使用最佳超参数） ====
model = BertLSTMClassifier(bert, hidden_dim=256, num_classes=n_clusters, bidirectional=True, dropout_rate=0.2).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
criterion = nn.CrossEntropyLoss()
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "train_precision": [], "val_precision": [], "train_recall": [], "val_recall": [], "train_f1": [], "val_f1": []}
best_val_acc = 0.0

for epoch in range(15):
    # 训练阶段
    model.train()
    total_loss = 0.0
    train_preds, train_truths = [], []
    for input_ids, masks, labels in tqdm(train_loader, desc=f"Epoch {epoch+1} Training"):
        input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(input_ids, masks)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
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
    model.eval()
    val_loss = 0.0
    val_preds, val_truths = [], []
    with torch.no_grad():
        for input_ids, masks, labels in tqdm(val_loader, desc=f"Epoch {epoch+1} Validation"):
            input_ids, masks, labels = input_ids.to(device), masks.to(device), labels.to(device)
            logits = model(input_ids, masks)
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
    # 保存当前最佳模型参数（根据验证 Acc）
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_bert_lstm_model.pth")

# 加载最佳模型参数并输出验证集分类报告
model.load_state_dict(torch.load("best_bert_lstm_model.pth"))
model.eval()
init_val_preds, init_val_truths = [], []
with torch.no_grad():
    for batch in val_loader:
        input_ids, masks, labels = [x.to(device) for x in batch]
        logits = model(input_ids, masks)
        preds = torch.argmax(logits, dim=1)
        init_val_preds.extend(preds.cpu().numpy())
        init_val_truths.extend(labels.cpu().numpy())
print("BERT+BiLSTM 模型 验证集分类报告:")
print(classification_report(init_val_truths, init_val_preds, target_names=[sentiment_label_map_cn[x] for x in sorted(set(init_val_truths))], zero_division=0))

# ==== 10. 训练过程指标可视化 ====
epochs_range = range(1, len(history["train_loss"]) + 1)
# 绘制 Loss 曲线
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_loss"], '-o', color=PAPER_COLORS[0], label='Train Loss')
plt.plot(epochs_range, history["val_loss"], '-o', color=PAPER_COLORS[1], label='Val Loss')
plt.xlabel('Epoch', fontproperties=myfont); plt.ylabel('Loss', fontproperties=myfont)
plt.title('训练和验证 Loss 曲线', fontproperties=myfont)
plt.legend(prop=myfont); plt.grid(True); plt.tight_layout()
plt.savefig("train_val_loss_curve.png", bbox_inches='tight')
plt.show()

# 绘制 Accuracy 曲线
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_acc"], '-o', color=PAPER_COLORS[0], label='Train Acc')
plt.plot(epochs_range, history["val_acc"], '-o', color=PAPER_COLORS[1], label='Val Acc')
plt.xlabel('Epoch', fontproperties=myfont); plt.ylabel('Accuracy', fontproperties=myfont)
plt.title('训练和验证 Accuracy 曲线', fontproperties=myfont)
plt.legend(prop=myfont); plt.grid(True); plt.tight_layout()
plt.savefig("train_val_acc_curve.png", bbox_inches='tight')
plt.show()

# 绘制 Precision 曲线
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_precision"], '-o', color=PAPER_COLORS[2], label='Train Precision')
plt.plot(epochs_range, history["val_precision"], '-o', color=PAPER_COLORS[4], label='Val Precision')
plt.xlabel('Epoch', fontproperties=myfont); plt.ylabel('Precision', fontproperties=myfont)
plt.title('训练和验证 Precision 曲线', fontproperties=myfont)
plt.legend(prop=myfont); plt.grid(True); plt.tight_layout()
plt.savefig("train_val_precision_curve.png", bbox_inches='tight')
plt.show()

# 绘制 F1 Score 曲线
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_f1"], '-o', color=PAPER_COLORS[0], label='Train F1')
plt.plot(epochs_range, history["val_f1"], '-o', color=PAPER_COLORS[1], label='Val F1')
plt.xlabel('Epoch', fontproperties=myfont); plt.ylabel('F1 Score', fontproperties=myfont)
plt.title('训练和验证 F1 Score 曲线', fontproperties=myfont)
plt.legend(prop=myfont); plt.grid(True); plt.tight_layout()
plt.savefig("train_val_f1_curve.png", bbox_inches='tight')
plt.show()

# ==== 11. 验证集混淆矩阵 ====
cm_init = confusion_matrix(init_val_truths, init_val_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_init, annot=True, fmt="d", cmap="Blues",
            xticklabels=[sentiment_label_map_cn[x] for x in sorted(set(init_val_truths))],
            yticklabels=[sentiment_label_map_cn[x] for x in sorted(set(init_val_truths))],
            linewidths=0.5, linecolor='#f7f7f7', cbar=False)
plt.xlabel("Predicted", fontproperties=myfont); plt.ylabel("True", fontproperties=myfont)
plt.title("BERT+BiLSTM 验证集混淆矩阵", fontproperties=myfont)
plt.tight_layout(); plt.savefig("val_confusion_matrix.png", bbox_inches='tight')
plt.show()

# ==== 12. 模型性能对比汇总 ====
# 计算各模型在验证集上的评价指标
baseline_acc = accuracy_score(all_val_truths, all_val_preds)
baseline_prec = precision_score(all_val_truths, all_val_preds, average='macro', zero_division=0)
baseline_rec = recall_score(all_val_truths, all_val_preds, average='macro', zero_division=0)
baseline_f1 = f1_score(all_val_truths, all_val_preds, average='macro', zero_division=0)
bi_acc = accuracy_score(init_val_truths, init_val_preds)
bi_prec = precision_score(init_val_truths, init_val_preds, average='macro', zero_division=0)
bi_rec = recall_score(init_val_truths, init_val_preds, average='macro', zero_division=0)
bi_f1 = f1_score(init_val_truths, init_val_preds, average='macro', zero_division=0)

models = ["TF-IDF+SVM", "冻结BERT+FC", "BERT+BiLSTM"]
acc_list = [f"{svm_acc:.4f}", f"{baseline_acc:.4f}", f"{bi_acc:.4f}"]
prec_list = [f"{svm_prec:.4f}", f"{baseline_prec:.4f}", f"{bi_prec:.4f}"]
rec_list = [f"{svm_rec:.4f}", f"{baseline_rec:.4f}", f"{bi_rec:.4f}"]
f1_list = [f"{svm_f1:.4f}", f"{baseline_f1:.4f}", f"{bi_f1:.4f}"]
summary_df = pd.DataFrame({
    "模型": models,
    "准确率": acc_list,
    "精准率": prec_list,
    "召回率": rec_list,
    "F1": f1_list
})
print("\n模型性能对比:")
from tabulate import tabulate
print(tabulate(summary_df.values, headers=summary_df.columns, tablefmt="fancy_grid"))
summary_df.to_csv("模型性能对比报告.csv", index=False, encoding='utf-8-sig')
print("模型性能对比报告已自动导出：模型性能对比报告.csv")

# 绘制模型性能对比柱状图
metrics = ["准确率", "精准率", "召回率", "F1"]
model_names = ["TF-IDF+SVM", "冻结BERT+FC", "BERT+BiLSTM"]
model_values = [
    [svm_acc, svm_prec, svm_rec, svm_f1],
    [baseline_acc, baseline_prec, baseline_rec, baseline_f1],
    [bi_acc, bi_prec, bi_rec, bi_f1]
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
plt.tight_layout(); plt.savefig("model_performance_comparison.png", bbox_inches='tight')
plt.show()

# ==== 13. 情感趋势与分布可视化 ====
# 使用训练所得 BERT+BiLSTM 模型预测全量数据的情感标签
model.eval()
all_preds = []
with torch.no_grad():
    for input_ids, masks, _ in full_loader:
        input_ids, masks = input_ids.to(device), masks.to(device)
        logits = model(input_ids, masks)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
df['pred_sentiment'] = [sentiment_label_map_cn[p] for p in all_preds]  # 添加模型预测的情感类别列

# 按日期统计每日各情感评论数量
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

# 使用饼图展示总体情感分布
plt.figure(figsize=(5, 5))
sentiment_counts = df['pred_sentiment'].value_counts()
pie_colors = [PAPER_COLORS[i % len(PAPER_COLORS)] for i in range(len(sentiment_counts))]
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=140,
        colors=pie_colors, textprops={'fontsize': 12, 'fontproperties': myfont})
plt.title('总体情感分布', fontproperties=myfont, fontsize=14)
plt.tight_layout(); plt.savefig("sentiment_distribution_pie.png", bbox_inches='tight')
plt.show()

# 每日情感数量热力图
plt.figure(figsize=(10, 5))
sns.heatmap(daily_counts.T, annot=True, fmt='d', cmap='crest', cbar=True, linewidths=0.5,
            annot_kws={"fontsize": 10, "fontproperties": myfont})
plt.title('每日情感数量热力图', fontproperties=myfont, fontsize=14)
plt.xlabel('日期', fontproperties=myfont); plt.ylabel('情感', fontproperties=myfont)
plt.xticks(fontproperties=myfont); plt.yticks(fontproperties=myfont)
plt.tight_layout(); plt.savefig("daily_sentiment_heatmap.png", bbox_inches='tight')
plt.show()

# ==== 14. 主题（聚类）趋势与分布可视化 ====
# 按主题和情感统计每日评论数量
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
plt.tight_layout(); plt.savefig("theme_distribution_pie.png", bbox_inches='tight')
plt.show()

# ==== 15. 主题情感趋势预测 (Prophet) ====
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
            print(f"主题{cluster_id} - {sentiment}：预计还将持续 {days_left} 天（Prophet 预测评论热度将降至阈值以下）")
            print(f"    (热度预计持续到：{predicted_date})")
        else:
            print(f"当前日期：{now_str}")
            print(f"主题{cluster_id} - {sentiment}：未来 {predict_days} 天内预计仍有活跃 (评论趋势未降至阈值)")
        # 绘制历史与预测趋势图
        plt.figure(figsize=(8, 3))
        plt.plot(ts.index, ts.values, 'o-', color=PAPER_COLORS[0], label='历史数据')
        plt.plot(forecast['ds'], forecast['yhat'], '-', color=PAPER_COLORS[1], label='Prophet 预测')
        plt.axhline(threshold, color=PAPER_COLORS[4], ls='--', label='消亡阈值')
        plt.title(f"主题{cluster_id} - {sentiment} 未来{predict_days}天趋势预测", fontproperties=myfont, fontsize=12)
        plt.xlabel('日期', fontproperties=myfont); plt.ylabel('评论数', fontproperties=myfont)
        plt.xticks(rotation=45, fontproperties=myfont); plt.yticks(fontproperties=myfont)
        plt.legend(prop=myfont); plt.tight_layout()
        plt.savefig(f"prophet_cluster{cluster_id}_{sentiment}_trend.png", bbox_inches='tight')
        plt.show()

# ==== 16. 舆情危害检测与预警分析 ====
print("\n================= 舆情危害检测与预警分析 =================")

RISK_THRESHOLD = 0.6    # 负面评论占比高的阈值
GROWTH_RATIO = 2.0      # 负面评论激增倍数阈值
DANGER_WORDS = []

# 从情感词典自动加载负面词作为危险敏感词
neg_lexicon_path = "E:\省级文件\tsinghua.negative.gb.txt"

# 加载负面词
try:
    with open(neg_lexicon_path, 'r', encoding='utf-8') as f:
        DANGER_WORDS = [line.strip() for line in f if line.strip()]
except UnicodeDecodeError:
    with open(neg_lexicon_path, 'r', encoding='gbk') as f:
        DANGER_WORDS = [line.strip() for line in f if line.strip()]

print(f"已加载负面敏感词 {len(DANGER_WORDS)} 个作为危险词。")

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
    score += min(neg_growth/5.0, 1.0) * 0.1  # 负面增长相对 5 倍及以上记满 0.1 分
    return score, neg_ratio, sensitive, neg_growth

# 计算风险评分并整理为报告
from sklearn.metrics.pairwise import euclidean_distances
from collections import Counter
for c in sorted(df['cluster'].unique()):
    sub = df[df['cluster'] == c]
    risk_score, neg_ratio, sensitive, neg_growth = calc_risk_score(sub)
    # 统计高频词（取 Top8）
    all_words = []
    for text in sub['text']:
        all_words += [w for w in jieba.lcut(str(text)) if len(w) > 1]
    keywords = [w for w, _ in Counter(all_words).most_common(8)]
    # 选取代表句（距离聚类中心最近的两条评论）
    cluster_indices = sub.index.to_numpy()
    cluster_vecs = embeddings[cluster_indices]
    center_vec = kmeans.cluster_centers_[c] if 'kmeans' in locals() else cluster_vecs.mean(axis=0)
    dists = euclidean_distances(cluster_vecs, [center_vec]).reshape(-1)
    rep_orig_indices = cluster_indices[np.argsort(dists)[:2]]
    representatives = [df.loc[idx, 'text'] for idx in rep_orig_indices]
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

# 报告表头
headers = ['主题', '高频词', '代表句', '负面占比', '负面增长', '敏感词', '风险得分', '风险级别', '预警原因']
print(tabulate(summary_rows, headers, tablefmt="fancy_grid", showindex=False))

# 保存 CSV 报告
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