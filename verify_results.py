"""Run the lightweight checks, then verify the actual V8 and V9 model files on CPU."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
if __name__=="__main__":
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-B","experiments/v8_clean/verify_results.py"],cwd=root,check=True)
    subprocess.run([sys.executable,"-B","experiments/v9_clean/verify_results.py"],cwd=root,check=True)
    sys.path.insert(0,str(root))
    import torch
    from scripts.inspect_v9 import load
    torch.set_num_threads(2)
    with torch.inference_mode():
        x=torch.linspace(-1,1,2*3*224*224).reshape(2,3,224,224)
        for seed in (42,123,2026):
            model,_=load(seed)
            for tensor,shape in ((model(x),(2,6)),(model.extract_features(x),(2,640))):
                if tensor.shape!=shape or not torch.isfinite(tensor).all():
                    raise ValueError(f"Invalid model output, seed {seed}")
            print("Verified root checkpoint",seed)
