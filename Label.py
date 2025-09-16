import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# 1. 读取数据
data_path = r"E:\省级文件\bilibili-comment-crawler-master\曾经我也想过一了百了_哔_评论.xlsx"
df = pd.read_excel(data_path)
comments = df[['评论内容', '评论时间']].dropna(subset=['评论内容']).reset_index(drop=True)

# 2. 加载三分类情感分析模型
MODEL_NAME = "IDEA-CCNL/Erlangshen-RoBERTa-110M-Sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

# 3. 批量预测
def predict_sentiment(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
    return preds

batch_size = 32
results = []
comment_texts = comments['评论内容'].astype(str).tolist()

for i in tqdm(range(0, len(comment_texts), batch_size), desc="情感分析中"):
    batch = comment_texts[i:i+batch_size]
    preds = predict_sentiment(batch)
    results.extend(preds)

# 4. 映射标签数字为中文
id2label = {0: '负面', 1: '中性', 2: '正面'}
comments['label'] = [id2label[x] for x in results]

# 5. 保存结果
save_path = r"E:\省级文件\bilibili-comment-crawler-master\曾经我也想过一了百了_哔_评论_自动打标_hf.xlsx"
comments.to_excel(save_path, index=False)
print("已保存带标签的文件：", save_path)

# 6. 按天统计每日情感
comments['评论时间'] = pd.to_datetime(comments['评论时间'], errors='coerce')
comments['date'] = comments['评论时间'].dt.date
daily_sentiment = comments.groupby(['date', 'label']).size().unstack(fill_value=0)
print(daily_sentiment)
