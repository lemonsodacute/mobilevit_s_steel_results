"""Build numbered figures from V8 metrics, without extra inference."""
from pathlib import Path
import json
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / 'reports/figures'
out.mkdir(parents=True,exist_ok=True)
ink,teal,blue,amber = "#183751","#037269","#365989","#aa4c27"
plt.rcParams.update({"font.size":11,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.titleweight":"bold"})
def save(fig,name):
    fig.savefig(out/(name+".png"),dpi=148,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)

def arrow(a,b):
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",lw=1.6,color=blue,shrinkA=1,shrinkB=1))
def box(x,y,w,h,title,sub,fill="#eaf2f9",color=ink):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.01,rounding_size=.11",
                                fc=fill,ec="none"))
    ax.text(x+w/2,y+h*.66,title,ha="center",va="center",weight="bold",fontsize=11,color=color)
    ax.text(x+w/2,y+h*.30,sub,ha="center",va="center",fontsize=9.5,color=color)
fig,ax=plt.subplots(figsize=(12,4.35))
ax.set(xlim=(0,12),ylim=(0,4.5))
ax.set_axis_off()
ax.text(0,4.15,"MobileViT-S V8 Clean",fontsize=19,weight="bold")
ax.text(12,4.15,"Luồng đặc trưng từ ROI đến 6 lớp",ha="right",fontsize=12,color=teal)
box(0,2,1.8,1.13,"ROI 224 × 224","fusion_3ch")
box(2.16,2,1.95,1.13,"MobileViT-S","5 lần BlurPool")
box(4.51,2,2.72,1.13,"Stages 2, 3, 4","RepMSDW → SE → ResCA","#d5f2e9",teal)
box(7.65,2,1.98,1.13,"Nhánh sâu","GAP  →  640")
box(7.65,.28,1.98,1.18,"Mean và std","768 → 640  ×  0,35")
box(10.14,2,1.86,1.13,"Cộng và FC","6 logits",ink,"white")
for x,y in [(1.8,2.16),(4.11,4.51),(7.23,7.65),(9.63,10.14)]:arrow((x,2.565),(y,2.565))
ax.plot([5.87,5.87],[2,.87],lw=1.5,c=blue)
arrow((5.87,.87),(7.65,.87))
ax.plot([9.63,11.07],[.87,.87],lw=1.5,c=blue)
arrow((11.07,.87),(11.07,2))
ax.text(.02,1.18,"Bên trong RepMSDW",weight="bold",color=teal,fontsize=12)
ax.text(.02,.74,"3×3, 5×5, 1×5, 5×1 và đường tắt",fontsize=11)
ax.text(.02,.34,"Từng nhánh có BatchNorm trước khi cộng.",fontsize=10)
save(fig,"fig01_architecture_overview")

def rows(f):
    with (root/"reports/tables"/(f+".csv")).open(encoding="utf8") as src:
        return list(csv.DictReader(src))
def simple(ax):
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)

paired=rows("table3_arch_ablation")
fig,ax=plt.subplots(figsize=(8,3.5),layout="constrained")
simple(ax)
for r,c in zip(paired,[teal,amber,blue]):
    values=[float(r[k]) for k in ("blur_v6_bp","blur_v8")]
    ax.plot([0,1],values,c=c,lw=2.5,marker="o",ms=7)
    ax.text(-.05,values[0],f"Seed {r['seed']}    {values[0]:.2f}",ha="right",va="center",color=c)
    ax.text(1.05,values[1],f"{values[1]:.2f}   ({float(r['test_blur_delta_pp']):+.2f})",va="center",color=c,weight="bold")
ax.set_xticks([0,1],["V6 BlurPool","V8 Clean"])
ax.set(xlim=(-.6,1.56),ylim=(55,71))
ax.set_title("Macro-F1 Blur (%) theo seed, chênh lệch tính bằng điểm phần trăm",loc="left",pad=12)
save(fig,"fig05_blur_by_seed")

reports=[json.loads(next((root/'evaluation').glob(f'*seed{s}_evaluation.json')).read_bytes()) for s in [42,123,2026]]
fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
for ax,split,title in zip(axes,("test_neu_clean","test_blur_7px","test_blur_11px"),("Clean","Blur 7 px","Blur 11 px")):
    count=np.sum([r["splits"][split]["confusion_matrix"] for r in reports],axis=0)
    assert count.sum()==1080
    ax.imshow(count,cmap="GnBu",vmin=0,vmax=180)
    for (i,j),v in np.ndenumerate(count):
        ax.text(j,i,str(v),va="center",ha="center",fontsize=10,color="white" if v>108 else ink)
    ax.set_title(title,pad=9)
    ax.set_xticks(range(6),["Cr","In","Pa","Pi","RS","Sc"])
    ax.set_yticks(range(6),reports[0]["class_names"] if split=="test_neu_clean" else ["Cr","In","Pa","Pi","RS","Sc"])
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
fig.suptitle("Nhãn thật theo hàng, dự đoán theo cột     /     Số lượt dự đoán của 3 seed",weight="bold")
save(fig,"fig06_confusion_matrices_comparison")

fig,ax=plt.subplots(figsize=(8,3.65),layout="constrained")
simple(ax)
test={r["split"]:r for r in rows("table4_stress_test")}
for field,c in zip(["seed42","seed123","seed2026","macro_f1_mean"],[teal,amber,blue,ink]):
    vals=[float(test[k][field]) for k in ("test_neu_clean","test_blur_7px","test_blur_11px")]
    avg=field=="macro_f1_mean"
    ax.plot([0,7,11],vals,c=c,lw=2.6 if avg else 1.2,ls="-" if avg else "--",marker="o")
    ax.text(11.25,vals[-1],f"{'Trung bình' if avg else field}   {vals[-1]:.2f}%",va="center",color=c,weight="bold" if avg else "normal")
ax.set(xlim=(-.5,15.8),ylim=(40,103))
ax.set_xticks([0,7,11],["Clean","7 px","11 px"])
ax.set_title("Macro-F1 (%) theo độ dài nhòe ngang",loc="left",pad=9)
save(fig,"fig09_progressive_stress_degradation")
