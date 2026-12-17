"""Build an offline reader from verified evaluation JSONs, with no model selection."""
import csv, html, json
from pathlib import Path
from statistics import mean, stdev
from collections import OrderedDict

ROOT=Path(__file__).resolve().parent
V8=ROOT.parent/"v8_clean/results"
V9=ROOT/"results"
LINK="21_MobileViT_S_V9_Clean_Kaggle.ipynb"
SEEDS=(42,123,2026)
BLUR="test_blur"
SPLITS=OrderedDict(test_neu_clean="Clean",test_glare="Glare",test_enriched="Enriched",
                   test_blur="Blur",test_blur_7px="Blur 7 px",test_blur_11px="Blur 11 px",val="Validation")
def read(p):return json.loads(p.read_bytes())
def write(p,s):p.write_bytes(s.encode("utf8"))
def savecsv(name,rows):
    with (ROOT/name).open("w",newline="",encoding="utf-8-sig") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def num(f):return f"{f:.2f}".replace(".",",")
def diff(f):return f"{f:+.2f}".replace(".",",")
def stats(xs):return f"{num(mean(xs))} ± {num(stdev(xs))}"
def mdtable(labels,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in (labels,["---"]+["---:"]*(len(labels)-1),*rows))
def htable(labels,rows):
    tr=lambda r,c:"<tr>"+"".join(f"<{c}>{html.escape(str(v))}</{c}>" for v in r)+"</tr>"
    return '<div class="scroll"><table><thead>'+tr(labels,"th")+'</thead><tbody>'+''.join(tr(r,"td") for r in rows)+'</tbody></table></div>'
def compare():
    e8,e9=(read(p/"environment.json") for p in (V8,V9))
    for k in ("seeds","manifest_lock_sha256","loss","scheduler","learning_rate","optimizer","amp","torch","timm","input_mode","batch_size","pretrained","epochs","dropout","label_smoothing","image_size","weight_decay","eta_min","warmup_epochs"):
        assert e8[k]==e9[k],k
    assert e9["recipe"]==dict(e8["recipe"],name="v9_clean",drop_path=.05,drop_path_location="ms_residual_after_project")
    def evaluations(p,v):
        return {s:read(p/f"evaluation/mobilevit_s_v{v}_seed{s}_evaluation.json") for s in SEEDS}
    a,b=evaluations(V8,8),evaluations(V9,9)
    d={s:read(V9/f"deploy/mobilevit_s_v9_seed{s}_deploy.json") for s in SEEDS}
    names=a[42]["class_names"]
    for r in (a,b,d):
        for s in SEEDS:
            assert r[s]["seed"]==s and r[s]["class_names"]==names and set(r[s]["splits"])==set(SPLITS)
    paired=[]
    table=[]
    for k,title in SPLITS.items():
        old,new=([r[s]["splits"][k]["macro_f1"] for s in SEEDS] for r in (a,b))
        gaps=[y-x for x,y in zip(old,new)]
        paired.append(dict(split=k,n=b[42]["splits"][k]["num_samples"],v8=mean(old),v8_sd=stdev(old),
                            v9=mean(new),v9_sd=stdev(new),delta_pp=mean(gaps),delta_sd=stdev(gaps),
                            **{f"delta_seed{s}_pp":g for s,g in zip(SEEDS,gaps)}))
        table.append((title,paired[-1]["n"],stats(old),stats(new),diff(mean(gaps))))
    savecsv("V9_vs_V8.csv",paired)
    write(ROOT/"V9_vs_V8.json",json.dumps(paired,indent=2,allow_nan=False))
    metric=next(r for r in paired if r["split"]==BLUR)
    goal=metric["v9"]>65.
    p=metric["delta_pp"]
    seedrows=[]
    for s in SEEDS:
        old,new=[r[s]["splits"][BLUR]["macro_f1"] for r in [a,b]]
        seedrows.append((s,a[s]["best_epoch"],b[s]["best_epoch"],num(old),num(new),diff(new-old),
                         num(b[s]["splits"]["test_blur_7px"]["macro_f1"]),num(b[s]["splits"]["test_blur_11px"]["macro_f1"])))
    classes=[]
    for k in (BLUR,"test_blur_7px","test_blur_11px","test_enriched"):
        for i,label in enumerate(names):
            for s in SEEDS:
                left,right=(r[s]["splits"][k] for r in (a,b))
                av,bv=(r["per_class_f1"][label] for r in (left,right))
                c0,c1=(r["confusion_matrix"][i] for r in (left,right))
                assert sum(c0)==sum(c1)
                most=max((j for j in range(len(c1)) if j!=i),key=c1.__getitem__)
                classes.append(dict(split=k,label=label,seed=s,v8=av,v9=bv,delta_pp=bv-av,support=sum(c0),
                                    tp_v8=c0[i],tp_v9=c1[i],top_confusion_v9=names[most] if c1[most] else "",errors_to_top_v9=c1[most]))
    savecsv("by_class.csv",classes)
    byclass=[]
    for name in names:
        rows=[r for r in classes if r["label"]==name and r["split"]==BLUR]
        row123,=[r for r in rows if r["seed"]==123]
        byclass.append((name,num(mean(r["v8"] for r in rows)),num(mean(r["v9"] for r in rows)),
                        diff(mean(r["delta_pp"] for r in rows)),num(row123["v8"]),num(row123["v9"]),
                        row123["top_confusion_v9"] or "—",row123["errors_to_top_v9"]))
    diag=[r for r in classes if r["seed"]==123 and r["split"]==BLUR]
    worst=min(diag,key=lambda r:r["delta_pp"])
    best=max(diag,key=lambda r:r["delta_pp"])
    hw=[]
    def hardware(title,records):
        hw.append((title,f"{mean(x['params_m'] for x in records):.4f}".replace(".",","),
                           f"{mean(x['macs_g'] for x in records):.4f}".replace(".",","),
                           stats([x["gpu_latency_ms"] for x in records])))
    hardware("V8 gốc · phiên V8",list(a.values()))
    path=V9/"deploy/v8_hardware.json"
    if path.is_file():
        rec=read(path)
        checks=read(ROOT/"trial/v8_sha.json")
        for x in rec:
            assert x["sha256"]==checks[f"mobilevit_s_v8_seed{x['seed']}_best.pth"]
            assert "T4" in x["gpu"] and x["batch_size"]==1 and x["runs"]==300
        for deploy in (False,True):
            part=[x for x in rec if x["deploy"]==deploy]
            if sorted(x["seed"] for x in part)==list(SEEDS):
                hardware(("V8 deploy" if deploy else "V8 gốc")+" · đo lại phiên V9",part)
    hardware("V9 gốc",list(b.values()))
    hardware("V9 deploy",list(d.values()))
    before,after=[mean(r[s]["gpu_latency_ms"] for s in SEEDS) for r in (b,d)]
    deployrows=[]
    for s in SEEDS:
        for k in SPLITS:
            f,g=b[s]["splits"][k],d[s]["splits"][k]
            deployrows.append(dict(seed=s,split=k,images=f["num_samples"],changed_predictions=g["changed_predictions"],
                          max_abs_logit_delta=g["max_abs_logit_delta"],macro_f1=f["macro_f1"],macro_f1_deploy=g["macro_f1"],
                          latency_ms=b[s]["gpu_latency_ms"],latency_deploy_ms=d[s]["gpu_latency_ms"]))
    savecsv("deploy_check.csv",deployrows)
    nchange=sum(x["changed_predictions"] for x in deployrows)
    nevals=sum(x["images"] for x in deployrows)
    title="MobileViT-S V9 Clean so với V8"
    top=f"Blur gộp đạt {num(metric['v9'])} ± {num(metric['v9_sd'])}% Macro-F1, chênh {diff(p)} điểm phần trăm so với V8. "
    top+=("Đã vượt mốc 65%." if goal else f"Trung bình ba seed còn thiếu {num(65-metric['v9'])} điểm phần trăm để đạt 65%.")
    md=["# "+title,top]
    htmlparts=['<header><small>KAGGLE TESLA T4 &nbsp; / &nbsp; 3 SEED × 80 EPOCH</small><h1>'+title+'</h1><p>'+top+'</p></header>']
    def heading(t):
        md.append('## '+t);htmlparts.append('<h2>'+html.escape(t)+'</h2>')
    def text(t):
        md.append(t);htmlparts.append('<p>'+html.escape(t)+'</p>')
    def show(labels,rows):
        md.append(mdtable(labels,rows));htmlparts.append(htable(labels,rows))
    heading("Bốn chỉ số nhóm và ba tập đối chiếu")
    show(["Tập","Số ảnh","V8 (%)","V9 (%)","Δ (điểm %)"],table)
    text("Hai cột dùng Macro-F1 của checkpoint gốc, trung bình ± độ lệch chuẩn mẫu (ddof=1) trên seed 42, 123 và 2026. Chênh lệch bằng V9 trừ V8 trước làm tròn. Blur được tính trực tiếp trên 720 dự đoán gộp từ 7 px và 11 px.")
    heading("Blur theo từng seed")
    show(["Seed","Best V8","Best V9","V8 (%)","V9 (%)","Δ (điểm %)","V9 7 px","V9 11 px"],seedrows)
    text(f"Seed 123 thay đổi từ {seedrows[1][3]}% lên {seedrows[1][4]}%.".replace(" lên "," xuống " if metric["delta_seed123_pp"]<0 else " lên ")+
         f" Có {sum(metric['delta_seed'+str(s)+'_pp']>0 for s in SEEDS)}/3 seed tăng điểm. Mỗi lượt đã hoàn tất 80 epoch. Cột Best ghi epoch được chọn bằng Macro-F1 validation, ưu tiên val_loss thấp hơn khi hòa.")
    heading("Lỗi trên ảnh nhòe")
    i,j=names.index("crazing"),names.index("rolled-in_scale")
    counts=[[sum(r[s]["splits"][BLUR]["confusion_matrix"][i][col] for s in SEEDS)
             for col in range(len(names))] for r in (a,b)]
    assert sum(counts[0])==sum(counts[1])==360
    text(f"Trong 360 lượt phân loại ảnh crazing (120 ảnh × 3 seed), V8 nhận đúng {counts[0][i]} lượt và V9 nhận đúng {counts[1][i]} lượt. V9 nhầm {counts[1][j]} lượt thành rolled-in_scale. "
         f"Riêng seed 123, V9 nhận đúng {b[123]['splits'][BLUR]['confusion_matrix'][i][i]}/120 ảnh crazing.")
    show(["Lớp","V8 TB","V9 TB","Δ (điểm %)","V8 · 123","V9 · 123","123 dễ nhầm thành","Số ảnh"],byclass)
    text(f"Ở seed 123, chênh lệch F1 lớn nhất thuộc lớp {best['label']} ({diff(best['delta_pp'])} điểm phần trăm), nhỏ nhất thuộc lớp {worst['label']} ({diff(worst['delta_pp'])} điểm phần trăm). Mỗi lớp có 120 ảnh Blur. Hai cột cuối ghi nhầm lẫn phổ biến nhất của V9 ở seed 123.")
    heading("Tốc độ trước và sau switch_to_deploy()")
    show(["Phiên bản","Params (M)","MACs (G)","T4 (ms/ảnh)"],hw)
    text(f"Trên V9, độ trễ thay đổi {diff((after/before-1)*100)}% khi gộp các nhánh RepMSDW trên bản sao đã chuyển sang eval(). Có {nchange}/{nevals} lượt dự đoán đổi nhãn qua 7 tập × 3 seed. Mẫu Blur được đếm ở cả tập con lẫn tập gộp. Độ lệch logit tuyệt đối lớn nhất trên T4 là {max(x['max_abs_logit_delta'] for x in deployrows):.3g}.")
    text("Đo với batch 1, 100 lần làm nóng và 300 lần tính giờ trên mỗi checkpoint. MACs tính bằng THOP có bộ đếm cho BlurPool. Cột T4 dùng trung bình ± độ lệch chuẩn của ba giá trị theo seed. Gộp nhánh là thao tác tối ưu suy luận, thực hiện sau khi chốt trọng số.")
    heading("Cách đọc thí nghiệm")
    text("V9 chỉ thêm DropPath 0,05 sau phép chiếu ở nhánh dư đa tỉ lệ của các stage 2, 3 và 4. Khi train, mỗi mẫu có 5% khả năng bỏ qua nhánh này ở từng khối, còn đường tắt vẫn truyền thông tin. Khi đánh giá, mọi nhánh đều hoạt động trước khi gộp.")
    text("Giữ cấu hình V8 với 6.600 ảnh train_aug, fusion_3ch, 224 × 224, khởi tạo từ đầu, dropout 0,20, AdamW, batch 32, AMP FP16, warmup 5 epoch rồi cosine. Không thêm nhòe, tăng cường trực tuyến, EMA hoặc trọng số theo nguồn. Cả ba seed được chốt bằng validation trước khi đánh giá test.")
    audit=read(V9/"v9_data_audit.json")
    assert all(not any(v.values()) for v in audit["overlaps"].values())
    train=audit["partitions"]["train_aug"]
    text(f"Kiểm tra dữ liệu ghi nhận {train['rows']:,} dòng train và {train['pixel_hashes']:,} ảnh khác nhau theo mã băm pixel. Một cặp trùng nằm trong tập train. Không phát hiện trùng mã gốc hoặc pixel giữa train, validation, Clean và Enriched. Giữ nguyên manifest của nhóm.".replace(",",".",2))
    text("Đây là so sánh thăm dò trên ba seed. Điểm Blur của V8 đã được biết khi đặt mục tiêu V9, nên cần tập độc lập để xác nhận khả năng tổng quát hóa. Chênh lệch giữa các seed chưa đủ để kết luận nguyên nhân là học thuộc.")
    heading("Dữ liệu đối chiếu")
    links=[("Kết quả V9","../../notebooks/03_Results_MobileViT_S_V9.ipynb"),("Notebook huấn luyện trên Kaggle",LINK),("Đối chứng V8","../v8_clean/results/"),
           ("So sánh theo seed","V9_vs_V8.csv"),("Phân tích từng lớp","by_class.csv"),("Đối chiếu deploy","deploy_check.csv"),
           ("240 epoch","results/histories/all_epochs.json"),("Bảng gốc","results/metrics.csv"),("Môi trường","results/environment.json")]
    md.append(" · ".join("["+lab+"]("+url+")" for lab,url in links))
    htmlparts.append('<footer>'+' '.join(f'<a href="{url}">{lab}</a>' for lab,url in links)+'</footer>')
    style="""*{box-sizing:border-box}body{margin:0;color:#10283c;background:#edf1f4;font:16px/1.6 'Segoe UI',Arial,sans-serif}main{max-width:1060px;background:white;margin:20px auto;padding:clamp(16px,4vw,48px)}header{border-top:6px solid #12af9b;background:#12304a;color:white;padding:26px}header p{color:#dcfbf1;margin:0;font-size:20px}small{letter-spacing:2px}h1{line-height:1.18;font-size:clamp(26px,4vw,42px);margin:12px 0}h2{margin:30px 0 12px;font-size:22px}p{margin:10px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;padding:9px;border-bottom:1px solid #d6e3e9}td:first-child,th:first-child{text-align:left;font-weight:600}th{font-size:14px;background:#e3ecf2}tbody tr:nth-child(even){background:#f6f9fb}main>.scroll:first-of-type tbody tr:nth-child(4){color:#075a4d;background:#d8f5ee;font-weight:700}a{color:#075c91;display:inline-block;margin-right:14px}footer{border-top:1px solid #ccd8df;padding-top:12px}@media print{main{margin:0;padding:0}.scroll{overflow:visible}h2{break-after:avoid}table{font-size:11px;break-inside:avoid}td,th{padding:4px}header{color:#10283c}header p{color:#075a4d}}"""
    write(ROOT/"README.md","\n\n".join(md)+"\n")
    write(ROOT/"V9_vs_V8.html",f'<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style><main>'+''.join(htmlparts)+'</main></html>')
    print(top)
    print(*table,*seedrows,*byclass,*hw,sep="\n")
    print("Changed",nchange,nevals)
if __name__=="__main__":
    compare()
