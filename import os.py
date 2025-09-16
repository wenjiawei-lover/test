import os
import requests
from docx import Document
from docx.shared import Inches

# 图片和文档临时保存路径
img_dir = "firewall_lab_imgs"
if not os.path.exists(img_dir):
    os.makedirs(img_dir)

doc = Document()
doc.add_heading('Windows防火墙实验过程与截图', 0)

steps = [
    ("1. 查看允许的程序", 
     "路径：控制面板 → 系统和安全 → Windows防火墙 → 允许的程序\n说明：查看当前已被防火墙允许通过的程序。",
     "https://files-cdn.cnblogs.com/files/huiyi0304/20151209160144113.png"),
    ("2. 查看入站规则", 
     "路径：控制面板 → 系统和安全 → Windows防火墙 → 高级设置 → 入站规则\n说明：检查系统已有的入站规则。",
     "https://img-blog.csdnimg.cn/20190521204536399.png"),
    ("3. nc监听端口时弹出防火墙安全警报", 
     "操作：在命令行运行 nc.exe -t -l -p 2000 -e cmd.exe\n说明：防火墙弹出提示，询问是否允许 nc.exe 访问网络。",
     "https://img-blog.csdnimg.cn/20180913101524484.png"),
    ("4. 入站规则中自动出现nc规则", 
     "说明：运行 nc.exe 后，防火墙自动为其生成入站规则。",
     "https://img-blog.csdnimg.cn/20190329164943155.png"),
    ("5. Kali连接Win7失败（SYN_SENT）", 
     "操作：Kali终端 nc -t 192.168.3.224 2000，Win7用 netstat -ano|more 查看连接状态。\n说明：状态为 SYN_SENT，连接未建立。",
     "https://pic3.zhimg.com/80/v2-1da7635f8d663b19533ed6a7b8396ce4_1440w.png"),
    ("6. 删除nc入站规则", 
     "说明：选中自动生成的nc入站规则，右键删除。",
     "https://img-blog.csdnimg.cn/20190414110651251.png"),
    ("7. 新建自定义入站规则", 
     "说明：创建一条只允许2000端口TCP流量的自定义入站规则。",
     "https://img-blog.csdnimg.cn/20200106165456812.png"),
    ("8. Kali再次连接Win7（established）", 
     "操作：Kali终端 nc -t 192.168.3.224 2000，Win7用 netstat -ano|more 查看连接状态。\n说明：状态为 established，连接已建立。",
     "https://img-blog.csdnimg.cn/20200701140727180.png"),
]

def download_image(url, save_dir, idx):
    ext = url.split('.')[-1]
    ext = ext.split('?')[0]
    img_path = os.path.join(save_dir, f"img_{idx}.{ext}")
    if not os.path.exists(img_path):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            with open(img_path, 'wb') as f:
                f.write(r.content)
            return img_path
        except Exception as e:
            print(f"图片下载失败: {url}，错误: {e}")
            return None
    return img_path

for idx, (title, desc, img_url) in enumerate(steps, 1):
    doc.add_heading(title, level=1)
    doc.add_paragraph(desc)
    img_path = download_image(img_url, img_dir, idx)
    if img_path:
        try:
            doc.add_picture(img_path, width=Inches(5))
        except Exception as e:
            doc.add_paragraph(f"图片插入失败: {img_path}")
    else:
        doc.add_paragraph(f"图片下载失败: {img_url}")

doc.save('Windows防火墙实验报告.docx')
print("Word文档生成完毕：Windows防火墙实验报告.docx")
