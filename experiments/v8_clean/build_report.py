"""Build the report from verified evaluation files. No training, network or GPU required."""
import base64
import contextlib
import csv
import html
import io
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nb

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'results'
REF = ROOT.parent / 'v6_blurpool/results'
SEEDS = [42, 123, 2026]
TEAM = dict(Clean='test_neu_clean', Glare='test_glare', Enriched='test_enriched', Blur='test_blur')
ALL = {'Validation': 'val', **TEAM, 'Blur 7 px': 'test_blur_7px', 'Blur 11 px': 'test_blur_11px'}


def read(path):
    return json.loads(path.read_bytes())


def write(name, text):
    (ROOT / name).write_bytes((text.rstrip() + '\n').encode('utf-8'))


def summary(path):
    with (path / 'summary.csv').open(encoding='utf-8-sig') as src:
        return {r['split']: {k:float(v) for k, v in r.items() if k != 'split'} for r in csv.DictReader(src)}


def fmt(x, signed=False):
    if signed and 0 < abs(x) < 0.005:
        return format(x,'+.4f').replace('.', ',')
    return format(x, '+.2f' if signed else '.2f').replace('.', ',')


def metric(data, split):
    row = data[split]
    return fmt(row['macro_f1_mean']) + ' ± ' + fmt(row['macro_f1_std'])


def delta(split):
    return new[split]['macro_f1_mean'] - old[split]['macro_f1_mean']


def load_reports(path):
    records = [read(next((path / 'evaluation').glob(f'*seed{s}_evaluation.json'))) for s in SEEDS]
    assert [r['seed'] for r in records] == SEEDS
    return records


def table(rows):
    def line(row):
        return '| ' + ' | '.join(map(str, row)) + ' |'
    return '\n'.join([line(rows[0]), '|'+'---|'+'---:|'*(len(rows[0])-1), *map(line, rows[1:])])


old, new = summary(REF), summary(RUN)
a, b = load_reports(REF), load_reports(RUN)
labels = b[0]['class_names']
assert labels[0] == 'crazing' and all(r['class_names'] == labels for r in a+b)
hist = [read(next((RUN/'histories').glob(f'*seed{s}_history.json'))) for s in SEEDS]
checks = read(RUN / 'validation_compare.json')['summary']
env = read(RUN / 'environment.json')
audit = read(RUN / 'v8_data_audit.json')
assert audit['partitions']['train_aug']['pixel_hashes'] == 6599
assert env['manifest_lock_sha256'] == read(REF/'environment.json')['manifest_lock_sha256']
scores = [['Seed', 'Best epoch', *TEAM]]
paired = [['Tập', 'Ảnh / seed', 'V6 BlurPool', 'V8 Clean', 'Δ (điểm %)']]
for r in b:
    scores.append([r['seed'],r['best_epoch'],*[fmt(r['splits'][key]['macro_f1']) for key in TEAM.values()]])
scores.append(['Mean ± Std', '—', *[metric(new, k) for k in TEAM.values()]])
for title, key in ALL.items():
    paired.append([title,b[0]['splits'][key]['num_samples'],metric(old,key),metric(new,key),fmt(delta(key),True)])


def cls(reports, label, split='test_blur'):
    return mean(r['splits'][split]['per_class_f1'][label] for r in reports)


classes = [['Lớp', 'V6 BlurPool gộp', 'V8 gộp', 'Δ (điểm %)', 'V8 7 px', 'V8 11 px']]
for name in labels:
    classes.append([name,fmt(cls(a,name)),fmt(cls(b,name)),fmt(cls(b,name)-cls(a,name),True),
                    fmt(cls(b,name,'test_blur_7px')),fmt(cls(b,name,'test_blur_11px'))])
diffs = [y['splits']['test_blur']['macro_f1'] - x['splits']['test_blur']['macro_f1'] for x,y in zip(a,b)]
assert abs(mean(diffs) - delta('test_blur')) < 1e-8
target = new['test_blur']['macro_f1_mean'] > 65
conclusion = (f"Blur gộp đạt {metric(new,'test_blur')}% Macro-F1, "
              f"{'vượt' if target else 'chưa vượt'} mục tiêu trung bình 65%. "
              f"So với V6 BlurPool, chênh lệch là {fmt(mean(diffs),True)} điểm phần trăm. "
              f"Có {sum(d > 0 for d in diffs)}/3 seed tăng điểm. "
              f"Độ lệch chuẩn giữa các seed tăng từ {fmt(old['test_blur']['macro_f1_std'])} "
              f"lên {fmt(new['test_blur']['macro_f1_std'])} điểm. "
              f"Enriched giảm {fmt(-delta('test_enriched'))} điểm.")
votes = [sum(r['splits']['test_blur']['confusion_matrix'][0][i] for r in b) for i in range(6)]
wrong = max(range(1,6), key=lambda i:votes[i])
errors = (f"Trong {sum(votes)} lượt dự đoán crazing trên ảnh nhòe, mô hình nhận đúng {votes[0]} lượt. "
          f"Lỗi thường gặp nhất của lớp này là nhầm sang {labels[wrong]} ({votes[wrong]} lượt). "
          "Mỗi ảnh được chấm bởi ba mô hình nên đây là số lượt dự đoán. Bảng dưới ghi F1 theo lớp, trung bình ba seed.")
gap, late = checks['train_val_gap_last10_pp'], checks['val_f1_last10_pct']
diagnosis = (f"Ở 10 epoch cuối, chênh lệch accuracy train trừ validation trung bình là "
             f"{fmt(gap['trial_mean'])} điểm phần trăm, so với {fmt(gap['baseline_mean'])} của V6 BlurPool. "
             f"Macro-F1 validation cùng giai đoạn đạt {fmt(late['trial_mean'])}% so với {fmt(late['baseline_mean'])}%. "
             "Epoch tốt nhất chỉ là mốc lựa chọn bằng validation. Chỉ riêng mốc này chưa chứng minh học thuộc hay rò rỉ dữ liệu.")
hw = new['val']
cost = (f"THOP đo {hw['params_m_mean']:.4f} M tham số và {hw['macs_g_mean']:.4f} G MACs, tính cả lọc theo kênh. "
        f"V6 BlurPool dùng {old['val']['macs_g_mean']:.4f} G MACs. "
        f"Độ trễ trên Kaggle Tesla T4 là {fmt(hw['gpu_latency_ms_mean'])} ± {fmt(hw['gpu_latency_ms_std'])} ms/ảnh "
        f"với batch 1, 100 lượt làm nóng và 300 lượt đo mỗi seed. timm {env['timm']}, PyTorch {env['torch']}.")
title = 'MobileViT-S V8 Clean'
sections = [
    ('Kết quả trên Kaggle Tesla T4', conclusion,
     'Macro-F1 (%) trên sáu lớp, trung bình ± độ lệch chuẩn mẫu (ddof=1). Mỗi seed huấn luyện từ đầu 80 epoch. '
     'Chọn trọng số có Macro-F1 validation cao nhất, ưu tiên validation loss thấp hơn khi hòa trong dung sai 0,00001 trên thang 0–1. Chốt cả ba checkpoint trước khi chấm test.', scores),
    ('So sánh với V6 BlurPool', paired,
     'Blur gộp tính trên 720 dự đoán mỗi seed, gồm 360 ảnh 7 px và 360 ảnh 11 px. Hai mức nhòe và Glare cùng xuất phát từ Clean. '
     'Tính Macro-F1 sau khi gộp ma trận nhầm lẫn của hai mức nhòe. Tính mọi chênh lệch trước khi làm tròn.',
     'Chênh lệch Blur theo thứ tự seed 42, 123 và 2026 là ' + ', '.join(fmt(d, True) for d in diffs) + ' điểm phần trăm. '
     'Thí nghiệm này được đề xuất sau khi đã xem kết quả V6 BlurPool và V7. Cỡ mẫu ba seed chỉ cho phép mô tả biến động quan sát được. '
     'V6 Clean vẫn là đối chứng đúng kiến trúc nhóm yêu cầu.'),
    ('Khi ảnh bị nhòe', errors, classes,
     'Cả ba seed đều có F1 bằng 0 ở lớp crazing khi nhòe 11 px. '
     'Ở mức nhòe này, mô hình vẫn nhận ra scratches với F1 trung bình ' +
     fmt(cls(b,'scratches','test_blur_11px')) + '%. '
     'Các vết nứt nhỏ có thể mất chi tiết dễ hơn các vết xước dài. Cần thí nghiệm riêng để kiểm tra giả thuyết này.',
     'So với V6 BlurPool, chênh lệch F1 trên Blur gộp theo lớp (điểm phần trăm) là ' +
     ', '.join(f'{label} {fmt(cls(b,label)-cls(a,label),True)}' for label in ('inclusion','patches','pitted_surface')) + '. '
     'Mỗi lớp đóng góp một phần sáu vào Macro-F1. Độ chênh ở 7 px là ' + fmt(delta('test_blur_7px'),True) +
     ' điểm và ở 11 px là ' + fmt(delta('test_blur_11px'),True) + ' điểm.'),
    ('Quá trình học', diagnosis),
    ('RepMSDW thay đổi điều gì?',
     'V8 thay khối đa tỉ lệ của V6 BlurPool ở ba tầng MobileViT. Mỗi kênh có bốn tích chập riêng 3×3, 5×5, 1×5 và 5×1 cùng đường tắt. Mỗi nhánh có BatchNorm. Hai nhánh bất đối xứng học từ các vùng ngang và dọc, với mục tiêu nhận ra kết cấu khi chi tiết suy giảm.',
     'V8 dùng RepMSDW của Kiên (codebypython, ddd364a), tắt kích hoạt bên trong để dùng BN và SiLU sẵn có ở phép chiếu. Thí nghiệm thay toàn bộ khối nên chưa tách được đóng góp riêng của hai nhánh bất đối xứng, BatchNorm và đường tắt.',
     'Bộ lọc BlurPool đối xứng 5×5 ở stem, 3×3 ở bốn bước tiếp theo tác động trên bản đồ đặc trưng. Giữ nguyên SE, ResCA, ghép mean/std từ 768 về 640 chiều với hệ số 0,35. Không đưa ảnh nhòe chuyển động vào train.',
     'Bảng chi phí và độ trễ dùng mô hình nhiều nhánh đã huấn luyện. Có thể gộp các nhánh tuyến tính thành một tích chập depthwise 5×5 khi suy luận. Chỉ thử gộp trên bản sao ở chế độ eval để kiểm tra tính tương đương.',
     cost),
    ('Điều kiện thí nghiệm',
     'ROI roi224-v1.0.0.zip, fusion_3ch, 224 × 224. Dùng đúng 6.600 dòng train_aug.csv đã tăng cường ngoại tuyến. '
     'Có một cặp ảnh patches giống nhau trong train. Kiểm tra theo mã ảnh gốc, pixel và phép biến đổi D4 không phát hiện trùng giữa các phân vùng train, validation và test gốc.',
     'AdamW, LR 0,001, weight decay 0,0005, warmup 5 epoch rồi cosine với eta_min 0,00001. Batch 32, AMP FP16, dropout 0,20, '
     'CrossEntropyLoss với label smoothing 0,05, ba nguồn cùng trọng số 1. Tắt tăng cường trực tuyến, EMA và dừng sớm.')]

fig, axes = plt.subplots(1, 3, figsize=(13,4), layout='constrained')
for h, s, color in zip(hist, SEEDS, ['#086772','#b8471e','#5549a2']):
    for ax, key, label in zip(axes, ['train_loss', 'val_loss','val_f1'], ['Train loss','Validation loss','Macro-F1 validation (%)']):
        values = [(x*100 if key=='val_f1' else x) for x in h[key]]
        ax.plot(range(1,81), values, color=color, label=f'Seed {s}', linewidth=1.25)
        ax.set_title(label, color='#12364f', weight='bold', loc='left')
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.12)
        ax.spines[['top','right']].set_visible(False)
    idx = h['best_epoch']
    axes[-1].scatter(idx, values[idx-1], color=color, edgecolor='white', s=75, zorder=6)
axes[0].legend(frameon=False)
fig.savefig(ROOT/'learning.png', dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9,4.8), layout='constrained')
for i, (reports, name, color) in enumerate([(a,'V6 BlurPool','#75849a'), (b,'V8 Clean','#00766f')]):
    bars=ax.barh([j+.18*(1-2*i) for j in range(6)], [cls(reports, name) for name in labels],
                 height=.32, color=color, label=name)
    ax.bar_label(bars, fmt='%.1f', padding=3, color=color)
ax.set_yticks(range(6), labels)
ax.invert_yaxis()
ax.set_xlim(0,110)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis='x', alpha=.16)
ax.set_title('Blur gộp    /    F1 từng lớp, trung bình ba seed (%)',loc='left',weight='bold',color='#12364f',pad=13)
ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.20))
fig.savefig(ROOT/'blur.png', dpi=130)
plt.close(fig)
figures = {2: ('blur.png','F1 theo lớp trên Blur gộp'), 3: ('learning.png','Dấu chấm chỉ checkpoint được chọn theo validation')}
links = ('[Notebook có sẵn kết quả](20_Results_MobileViT_S_V8_Clean.ipynb) · [HTML ngoại tuyến](Bao_cao_MobileViT_S_V8_Clean.html) · '
         '[Notebook train](19_MobileViT_S_V8_Clean_Kaggle.ipynb) · [Mô hình](trial/src/models/mobilevit_s_variants.py) · [Cấu hình](trial/configs/mobilevit_s.yaml)\n\n'
         '[Checkpoint](results/checkpoints/) · [240 JSON](results/histories/) · [Đánh giá](results/evaluation/) · [Bốn tập](results/macro_f1.csv) · '
         '[Bảy tập](results/summary.csv) · [Theo seed](results/metrics.csv) · [Môi trường](results/environment.json) · [Kiểm tra dữ liệu](results/v8_data_audit.json)')
md = ['# '+title, links]
page = [f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{max-width:920px;margin:auto;padding:4vw;font:17px/1.6 system-ui;color:#17354a;background:#fcfdfd}}
h1{{font-size:clamp(26px,5vw,44px);margin:0;line-height:1.2}} h2{{font-size:23px;margin:1.8em 0 .45em;color:#006b67}}
div{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{padding:.55em .75em;border-bottom:1px solid #dce5eb;text-align:right;white-space:nowrap}}th{{color:white;background:#17354a}}
td:first-child,th:first-child{{text-align:left}}tr:nth-child(odd){{background:#eef6f6}}img{{width:100%}}
p:first-of-type{{font-weight:600;font-size:1.12em}} @media print{{table,img{{break-inside:avoid}}}}
</style><body><h1>{title}</h1>"""]
book = nb.v4.new_notebook()
book.cells.append(nb.v4.new_markdown_cell('# '+title+'\n\nXem ngoại tuyến. Các ô bên dưới chỉ tính lại số liệu và hiển thị đồ thị.'))
for i,(header,*items) in enumerate(sections):
    text = '\n\n'.join(['## '+header, *[table(item) if isinstance(item,list) else item for item in items]])
    book.cells.append(nb.v4.new_markdown_cell(text))
    md.append(text)
    page.append('<h2>'+html.escape(header)+'</h2>')
    for item in items:
        if isinstance(item,str):
            page.append('<p>'+html.escape(item)+'</p>')
            continue
        page.append('<div><table>')
        for j, row in enumerate(item):
            tag = 'td' if j else 'th'
            page.append('<tr>'+''.join(f'<{tag}>{html.escape(str(v))}</{tag}>' for v in row)+'</tr>')
        page.append('</table></div>')
    if i in figures:
        name, alt = figures[i]
        img = base64.b64encode((ROOT/name).read_bytes()).decode()
        page.append(f'<img alt="{alt}" src="data:image/png;base64,{img}"><small>{alt}</small>')
        md.append(f'![{alt}]({name})\n\n{alt}.')
        code = f"from IPython.display import Image, display\ndisplay(Image(data=__import__('base64').b64decode('{img}')))"
        output = nb.v4.new_output('display_data',data={'image/png':img, 'text/plain':alt})
        book.cells.append(nb.v4.new_code_cell(code,execution_count=i-1,outputs=[output]))
write('Bao_cao_MobileViT_S_V8_Clean.html','\n'.join(page+['</body></html>']))
subset = [dict(seed=r['seed'],splits={k:{f:t[f] for f in ['macro_f1','confusion_matrix']} for k,t in r['splits'].items()}) for r in b]
code = (ROOT/'trial/macro_f1.py').read_text(encoding='utf-8')+'\nreports = '+json.dumps(subset,indent=1)+'\nprint(team_csv(team_scores(reports)), end="")'
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(code,{})
assert out.getvalue()==(RUN/'macro_f1.csv').read_text(encoding='utf-8')
book.cells.append(nb.v4.new_markdown_cell('## Tính lại bốn chỉ số từ ma trận nhầm lẫn'))
book.cells.append(nb.v4.new_code_cell(code,execution_count=3,outputs=[nb.v4.new_output('stream',name='stdout',text=out.getvalue())]))
for i,cell in enumerate(book.cells):
    cell.id = f'v8-{i:02}'
nb.validate(book)
write('20_Results_MobileViT_S_V8_Clean.ipynb',nb.writes(book))
md += ['## Tái lập và kiểm tra',
       'Từ gốc repo, chạy `python experiments/v8_clean/verify_results.py` để kiểm tra SHA-256, 240 JSON, lịch sử lựa chọn checkpoint, đầu ra mô hình và số liệu bảy tập. '
       'Dùng môi trường trong [environment.json](results/environment.json) và các thư viện liệt kê trong notebook 19. Tạo lại báo cáo bằng `python experiments/v8_clean/build_report.py` với matplotlib và nbformat.',
       'Notebook 19 mặc định ở TRAIN. Muốn chạy lại, chọn Tesla T4, bật Internet để cài phụ thuộc và tải đúng ROI đã khóa SHA-256. Chọn Save Version → Save & Run All. '
       'RESUME cần thư mục v8_clean của chính phiên này với transfer.json và seed*/last.pth. Thư mục results chỉ chứa ba checkpoint tốt nhất để đánh giá.',
       'Tham khảo [mã RepMSDW của Kiên](https://github.com/codebypython/vision-attention-ml/blob/ddd364af9cc894a3c84a6931490233762fcf962a/src/models/rep_ms_dw.py).']
write('README.md','\n\n'.join(md))
print(conclusion,table(scores),table(paired),table(classes),errors,diagnosis,cost,sep='\n')
