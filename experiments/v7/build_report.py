import sys,json,base64,csv,io,hashlib
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path.cwd()))
from macro_f1 import team_scores, team_csv, SPLITS, SEEDS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nbformat
import contextlib
from matplotlib.colors import LinearSegmentedColormap
def read(p):return Path(p).read_text(encoding="utf8")
def write(p,s):Path(p).write_bytes(s.encode("utf-8"))
def js(p):return json.loads(Path(p).read_bytes())
d=Path('clean')
reports=[js(d/f'evaluation/mobilevit_s_v7_seed{s}_evaluation.json') for s in SEEDS]
rows=team_scores(reports)
assert team_csv(rows)==read(d/'macro_f1.csv')
histories=[js(d/f'histories/mobilevit_s_v7_seed{s}_history.json') for s in SEEDS]
def fmt(x):return f'{x:.2f}'.replace('.',',')
def cells(row):return [fmt(row[k])+'%' for k in SPLITS]
table=[['Seed',*SPLITS],['Mean ± Std',*[fmt(rows['mean'][k])+' ± '+fmt(rows['std'][k]) for k in SPLITS]]]+[[str(s),*cells(rows[str(s)])] for s in SEEDS]
def line(r):return '| '+' | '.join(r)+' |'
mdtable='\n'.join([line(table[0]),'|---|---:|---:|---:|---:|',line(['**'+v+'**' for v in table[1]]),*[line(r) for r in table[2:]]])
fig,axs=plt.subplots(2,2,figsize=(12,10.8))
fig.subplots_adjust(top=.86,left=.11,right=.98,bottom=.078,wspace=.32,hspace=.47)
cmap=LinearSegmentedColormap.from_list('score',['#f1f6fa','#84d4cc','#0a6d72','#12364f'])
labels=['Nứt','Tạp chất','Mảng','Rỗ','Vảy cán','Xước']
fig.text(.035,.95,'MobileViT-S V7 Clean    /    Ma trận nhầm lẫn',color='#12364f',weight='bold',size=21)
fig.text(.035,.913,'Hàng là nhãn thật, cột là dự đoán. Ô ghi số lượt gộp ba seed. Tiêu đề ghi Macro-F1 trung bình từng seed.',color='#35526a',size=11.6)
for ax,(name,(key,n)) in zip(axs.flat,SPLITS.items()):
 a=sum(np.array(r['splits'][key]['confusion_matrix']) for r in reports)
 ax.imshow(a/a.sum(axis=1,keepdims=True),cmap=cmap,vmin=0,vmax=1,aspect='auto')
 ax.set_title(name+'   ·   '+fmt(rows['mean'][name])+'%',color='#12364f',fontsize=16,weight='bold',pad=10)
 ax.set_xticks(range(6),labels,rotation=25,ha='right')
 ax.set_yticks(range(6),labels)
 ax.tick_params(length=0,labelsize=10,pad=5,colors='#234052')
 ax.spines[:].set_visible(False)
 for i in range(6):
  for j in range(6):
   v=a[i,j]
   ax.text(j,i,str(v),ha='center',va='center',fontsize=13,weight='bold' if v else 'normal',color='white' if v>a[i].sum()*.55 else ('#a24113' if v else '#8496a6'))
fig.savefig(d/'confusion.png',dpi=130)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
for h,s,color in zip(histories,SEEDS,['#086772','#c45020','#5453a2']):
 epochs=range(1,81)
 axs[0].plot(epochs,h['train_loss'],color=color,label=f'Seed {s}')
 scores=100*np.array(h['val_f1'])
 axs[1].plot(epochs,scores,color=color,label=f'Seed {s} · epoch {h["best_epoch"]}',linewidth=1.4)
 b=h['best_epoch']
 axs[1].scatter(b,scores[b-1],color=color,edgecolor='white',s=75,zorder=6)
for ax,title in zip(axs,['Loss trên train','Macro-F1 validation (%) · điểm đánh dấu checkpoint tốt nhất']):
 ax.set_title(title,fontsize=12,loc='left',color='#12364f',weight='bold',pad=13)
 ax.set_xlabel('Epoch')
 ax.legend(frameon=False)
 ax.spines[['top','right']].set_visible(False)
 ax.grid(alpha=.17)
fig.savefig(d/'learning_curves.png',dpi=130)
plt.close(fig)
summary=next(csv.DictReader(read(d/'summary.csv').splitlines()))
title="MobileViT-S V7 Clean · Kết quả trên Kaggle Tesla T4"
lead='Macro-F1 (%) trên sáu lớp. Tính riêng cho mỗi seed rồi lấy trung bình và độ lệch chuẩn mẫu (ddof=1) từ số chưa làm tròn. Mỗi seed học đủ 80 epoch từ đầu. Theo thứ tự 42, 123 và 2026, các checkpoint tốt nhất theo validation nằm ở epoch '+', '.join(str(h['best_epoch']) for h in histories)+'.'
method='Mô hình giữ nguyên MS, SE, ResCA và ghép mean/std ba tầng 768 → 640. Chỉ đọc 6.600 mẫu train_aug.csv đã tăng cường ngoại tuyến. Không thêm nhòe, lật, chuyển vị, cắt hoặc đổi tương phản khi học. Ba nguồn cùng trọng số 1. CrossEntropyLoss có label smoothing 0,05. Chọn trực tiếp trọng số mô hình theo Macro-F1 validation, ưu tiên loss thấp hơn khi hòa. Không dùng EMA.'
training='Ảnh 224 × 224, fusion_3ch, batch vật lý 32, AMP FP16. AdamW với LR 0,001 và weight decay 0,0005, warmup 5 epoch rồi giảm theo cosine về gần 0,00001. Chỉ chấm test sau khi chốt ba checkpoint.'
hardware=f"THOP đo {fmt(float(summary['params_m_mean']))} triệu tham số và {float(summary['macs_g_mean']):.3f} G MACs. Độ trễ suy luận trên Tesla T4 với batch 1 đạt {fmt(float(summary['gpu_latency_ms_mean']))} ± {fmt(float(summary['gpu_latency_ms_std']))} ms/ảnh (100 lần làm nóng, 300 lần đo mỗi seed).".replace(f"{float(summary['macs_g_mean']):.3f}",f"{float(summary['macs_g_mean']):.3f}".replace('.',','))
blur='V7 Clean chỉ gặp nhòe chuyển động ngang ở bước đánh giá. Với mỗi seed, gộp dự đoán 7 px và 11 px thành 720 lượt trước khi tính Macro-F1. Không lấy trung bình hai điểm riêng. Blur và Glare cùng xuất phát từ 360 ảnh NEU Clean. Enriched gồm 140 ảnh Severstal và 70 ảnh X-SDD.'
v6rows=list(csv.DictReader(read('../v6/clean/summary.csv').splitlines()))
baseline={r['split']:float(r['macro_f1_mean']) for r in v6rows}
comparison='Thay đổi Macro-F1 so với V6 Clean, tính từ số chưa làm tròn, theo điểm phần trăm. '+', '.join(f"{key} {rows['mean'][key]-baseline[split]:+.2f}".replace('.',',') for key,(split,n) in SPLITS.items())+'. Hai thay đổi được thử cùng nhau nên chưa thể tách đóng góp của từng phần. V6 Clean vẫn là bản giữ nguyên kiến trúc theo yêu cầu ban đầu của nhóm.'
interpretation='V7 bổ sung tích chập depthwise 7×7 chạy song song 3×3 và 5×5 trên ba tầng cuối. Thay hệ số ghép cố định bằng 640 trọng số sigmoid học từ vector 768 chiều, ban đầu đều bằng 0,35. Mỗi ảnh có thể được gán trọng số khác nhau. Nhánh 7×7 xử lý đặc trưng bên trong mô hình, không tạo ảnh nhòe khi train.'
def total(key):
    return sum(np.array(r['splits'][key]['confusion_matrix']) for r in reports)
enriched, motion = total('test_enriched'), total('test_blur')
assert reports[0]['class_names'] == ['crazing','inclusion','patches','pitted_surface','rolled-in_scale','scratches']
assert (enriched[2,2],enriched[2,5],enriched[5,2],enriched[4,4]) == (88,6,16,105)
assert (motion[0,0],motion[0,4],motion[0,3],motion[2,2],motion[2,1]) == (0,218,142,135,108)
errors='Trên Enriched, cả ba seed V7 đều tăng Macro-F1 so với cùng seed V6 Clean. Cộng số lượt dự đoán qua ba seed, V7 nhận đúng 88/105 lượt patches, tăng từ 79/105. Số lượt patches bị gán thành scratches giảm từ 13 xuống 6. Chiều ngược lại tăng từ 10 lên 16. Lớp rolled-in_scale đúng 105/105 lượt. Mỗi ảnh được chấm ba lần, mỗi seed một lần.'
failure='Trên Blur, Macro-F1 giảm ở seed 42 và 123, tăng ở seed 2026. V7 bỏ sót toàn bộ 360 lượt crazing, trong đó 218 lượt thành rolled-in_scale và 142 lượt thành pitted_surface. Số lượt đúng của patches giảm từ 208 xuống 135 trên 360 lượt. Macro-F1 trung bình giảm từ 62,83% ở 7 px xuống 48,23% ở 11 px. Mở rộng vùng quan sát chưa đủ để nhận ra vết nứt khi chi tiết bị nhòe.'
note='V7 là thí nghiệm bổ sung sau khi đã xem kết quả V6. Cần giữ V6 Clean trong bảng chính nếu nhóm yêu cầu đúng kiến trúc đã chốt. Không dùng kết quả test để chọn seed hoặc epoch.'
info='\n\n'.join([lead,mdtable,'## Cách đọc kết quả Blur',blur,comparison,interpretation,'## Phân tích lỗi',errors,failure,note,'## Điều kiện thí nghiệm',method,training,hardware])
def img(name):return base64.b64encode((d/name).read_bytes()).decode()
html=read('../v6/Bao_cao_MobileViT_S_V6.html').split('<header>')[0].replace('<title>MobileViT-S V6','<title>MobileViT-S V7 Clean')
html+='<header>GIAO THỨC SẠCH   /   3 SEED × 80 EPOCH</header><h1>'+title+'</h1><p>'+lead+'</p><div><table><thead><tr>'+''.join('<th>'+k+'</th>' for k in table[0])+'</tr></thead><tbody>'
html+=''.join('<tr>'+''.join('<td>'+k+'</td>' for k in row)+'</tr>' for row in table[1:])+'</tbody></table></div>'
html+='<aside><h2>Cách đọc kết quả Blur</h2><p>'+blur+'</p><p>'+comparison+'</p></aside><p>'+interpretation+'</p><h2>Phân tích lỗi</h2>'+''.join('<p>'+k+'</p>' for k in [errors,failure,note])+'<h2>Điều kiện thí nghiệm</h2>'+''.join('<p>'+k+'</p>' for k in [method,training,hardware])
for fn,caption in [('confusion.png','Ma trận nhầm lẫn trên bốn tập'),('learning_curves.png','Quá trình huấn luyện ba seed')]:
 html+='<figure><img src="data:image/png;base64,'+img(fn)+'" alt="'+caption+'"><figcaption>'+caption+'</figcaption></figure>'
write(d/'Bao_cao_MobileViT_S_V7_Clean.html',html+'</html>\n')
nb=js(next(Path('../v6').glob('10*.ipynb')))
c=nb['cells']
c[0]['source']=('# '+title+'\n\n'+info+'\n\n## Ma trận nhầm lẫn\n').splitlines(True)
for idx,fn in [(1,'confusion.png'),(3,'learning_curves.png')]:
 cell=c[idx]
 cell['source'] = ("from base64 import b64decode\n"
                   "png = b64decode('" + img(fn) + "')\n"
                   "assert png.startswith(b'\\x89PNG')\n"
                   "try:\n    from IPython.display import Image, display\n"
                   "except ImportError:\n    print('Ảnh đã nhúng trong notebook, " + fn + "')\n"
                   "else:\n    display(Image(data=png))\n").splitlines(True)
 cell['outputs'][0]['data']['image/png']=img(fn)
 assert img(fn) in ''.join(cell['source'])
subset=[dict(seed=r['seed'],splits={k:{f:t[f] for f in ['macro_f1','confusion_matrix']} for k,t in r['splits'].items() if k!='val'}) for r in reports]
code=read('macro_f1.py')+'\nreports = '+json.dumps(subset,indent=1).replace('\n      ',' ').replace('\n     ]',']')+'\nprint(team_csv(team_scores(reports)),end="")\n'
out=io.StringIO()
with contextlib.redirect_stdout(out):exec(code,{})
assert out.getvalue()==read(d/'macro_f1.csv')
c[5]['source']=code.splitlines(True)
c[5]['outputs'][0]['text']=out.getvalue().splitlines(True)
nbfile=d/'13_Results_MobileViT_S_V7_Clean.ipynb'
write(nbfile,json.dumps(nb,ensure_ascii=False,indent=1))
nbformat.validate(nbformat.read(nbfile,as_version=4))
links='[Notebook kết quả](13_Results_MobileViT_S_V7_Clean.ipynb) · [Báo cáo HTML](Bao_cao_MobileViT_S_V7_Clean.html) · [Checkpoint](checkpoints/) · [Lịch sử](histories/) · [Đánh giá](evaluation/) · [Bảy tập](summary.csv) · [Theo seed](metrics.csv) · [Bốn tập](macro_f1.csv)'
write(d/'README.md','# '+title+'\n\n'+links+'\n\n'+info+'\n\n![Bốn ma trận](confusion.png)\n\n![Quá trình học](learning_curves.png)\n\nTừ gốc kho mã, chạy `python experiments/v7/verify_clean.py` để kiểm tra SHA-256, ba checkpoint, 240 JSON, các chỉ số từng tập và độ lệch chuẩn mẫu. Khi nạp checkpoint, dùng lớp MobileViTSVariant trong mã V7.\n')
print(mdtable,hardware,lead,comparison,sep='\n')