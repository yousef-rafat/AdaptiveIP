import os
import torch
import csv
import pandas as pd
from safetensors.torch import load_file

from dataset_synth import HFStreamingVideos
from model import StreamingNet
from train import load_core, hard_eval_video, normalized_float

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    core_fn, state_ch, size, name = load_core("dpt-large", device=device)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(device)
    
    ckpt_path = "/kaggle/input/datasets/yousefr/ip-dpt/ip_dpt-large (3).safetensors"
    state_dict = load_file(ckpt_path, device=str(device))
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded checkpoint: {ckpt_path}")

    val_dataset = HFStreamingVideos(
        "emirkisa/DAVIS-2017-480p-mp4", 
        mode="paths", size=512, max_frames=None, augment=False, 
        token="", rank=0, world=1,
        filter_fn=lambda p: "_raw_" in p
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, pin_memory=True, num_workers=2, batch_size=1
    )

    TAUS = [0.05, 0.1, 0.15, 0.2, 0.25]
    INTERVALS = [2, 3, 4, 6, 8]
    MAX_GAPS = [4, 8]
    
    MAX_VIDEOS = 30

    rows = []
    
    print(f"Starting evaluation on {MAX_VIDEOS} videos...")
    with torch.no_grad():
        for i, (path, img) in enumerate(val_loader):
            if i >= MAX_VIDEOS:
                break
                
            print(f"[{i+1}/{MAX_VIDEOS}] {path}")
            frames = normalized_float(img.to(device, non_blocking=True))
            chunk = 4 
            
            for tau in TAUS:
                mt, rr = hard_eval_video(model, frames, tau=tau, chunk=chunk)
                rows.append(("learned", f"tau={tau}", path, mt, rr))
                
            for k in INTERVALS:
                mt, rr = hard_eval_video(model, frames, interval=k, chunk=chunk)
                rows.append(("fixed", f"every={k}", path, mt, rr))
                
            for tau in TAUS:
                for mg in MAX_GAPS:
                    mt, rr = hard_eval_video(model, frames, tau=tau, max_gap=mg, chunk=chunk)
                    rows.append(("hybrid", f"tau={tau}|max_gap={mg}", path, mt, rr))

    out_csv = "hybrid_test_results.csv"
    with open(out_csv, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["mode", "setting", "filename", "mse_vs_full_compute", "refresh_rate"])
        w.writerows(rows)
    print(f"\nSaved raw results to {out_csv}")

    print("\n" + "="*60)
    print("ANALYZING RESULTS (Full Rate-Distortion Curve)")
    print("="*60)
    
    df = pd.read_csv(out_csv)
    
    fixed2 = df[(df["mode"] == "fixed") & (df["setting"] == "every=2")][["filename", "mse_vs_full_compute"]]
    fixed2 = fixed2.sort_values("mse_vs_full_compute").reset_index(drop=True)
    
    n = len(fixed2)
    fixed2.loc[:n//3-1, "stratum"] = "easy"
    fixed2.loc[n//3:2*n//3-1, "stratum"] = "medium"
    fixed2.loc[2*n//3:, "stratum"] = "hard"
    
    df = df.merge(fixed2[["filename", "stratum"]], on="filename", how="inner")
    
    print("\nPer-Stratum Rate-Distortion (All Tau Values):")
    for stratum in ["easy", "medium", "hard"]:
        print(f"\n--- {stratum.upper()} ---")
        sub = df[df["stratum"] == stratum]
        
        learned = sub[sub["mode"] == "learned"].groupby("setting").agg(
            mse=("mse_vs_full_compute", "mean"),
            refresh=("refresh_rate", "mean")
        ).sort_values("refresh")
        
        fixed = sub[sub["mode"] == "fixed"].groupby("setting").agg(
            mse=("mse_vs_full_compute", "mean"),
            refresh=("refresh_rate", "mean")
        ).sort_values("refresh")
        
        print("\nLearned:")
        print(learned.round(3))
        print("\nFixed:")
        print(fixed.round(3))
        
        hybrid = sub[(sub["mode"] == "hybrid") & (sub["setting"].str.contains("max_gap=4"))].groupby("setting").agg(
            mse=("mse_vs_full_compute", "mean"),
            refresh=("refresh_rate", "mean")
        ).sort_values("refresh")
        print("\nHybrid (max_gap=4):")
        print(hybrid.round(3))

if __name__ == "__main__":
    main()
