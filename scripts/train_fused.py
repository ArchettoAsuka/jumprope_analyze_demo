#!/usr/bin/env python3
"""
Step 4: 训练融合模型 (FusedModel)

组合所有模块: GatedEncoder + DecouplingHead + MultiTaskRegressor
总损失 = 主任务 + 辅助任务 + 相关性正则 + 分布先验 + 门控正则

用法:
    python scripts/train_fused.py [--config CONFIG]
"""

import argparse, os, random, sys, time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import JumpRopeDataset, collate_fn
from src.models.encoder import BaseEncoder
from src.models.regressor import MultiTaskRegressor
from src.models.soft_prior import DecouplingHead, PseudoLabelComputer
from src.models.gate_module import GatedEncoder
from src.models.fused_model import FusedModel, FusedLoss
from src.training.losses import MultiTaskMSELoss
from src.training.metrics import compute_metrics, format_metrics


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_config(path):
    with open(path, "r", encoding="utf-8") as f: return yaml.safe_load(f)


class FusedTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer, config, output_dir, device="cuda", tasks=None, label_stats=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.output_dir = Path(output_dir); self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tasks = tasks or model.tasks
        self.label_stats = label_stats or {}

        self.config = config
        tc = config.get("training", {})
        self.epochs = tc.get("epochs", 100)
        self.grad_clip = tc.get("grad_clip", 1.0)
        self.patience = tc.get("early_stop_patience", 20)
        self.log_interval = tc.get("log_interval", 1)

        prior_means = {t: 0.0 for t in ["肺活量","50米跑","立定跳远","坐位体前屈"] if t in self.tasks}
        prior_stds = {t: 1.0 for t in prior_means}
        self.criterion = FusedLoss(self.tasks, prior_means=prior_means, prior_stds=prior_stds,
                                   loss_weights=tc.get("fused_loss_weights"))
        self.pseudo = PseudoLabelComputer()
        self.val_mse = MultiTaskMSELoss(self.tasks)

        self.scheduler = self._build_scheduler()
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_no_improve = 0
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
        print(f"Loss weights: {self.criterion.weights}")

    def _build_scheduler(self):
        tc = self.config.get("training", {}); lc = tc.get("lr_schedule", {})
        wu = lc.get("warmup_epochs", 3)
        warmup = optim.lr_scheduler.LinearLR(self.optimizer, start_factor=lc.get("warmup_start_factor", 0.1), end_factor=1.0, total_iters=wu)
        cosine = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs - wu, eta_min=lc.get("min_lr", 1e-6))
        return optim.lr_scheduler.SequentialLR(self.optimizer, schedulers=[warmup, cosine], milestones=[wu])

    def train_epoch(self, epoch):
        self.model.train(); total = 0.0; parts = defaultdict(float); nb = len(self.train_loader)
        for bi, (skel, labels, _) in enumerate(self.train_loader):
            pseudo = self.pseudo.compute(skel); all_labels = {**labels, **pseudo}
            skel = skel.to(self.device); all_labels = {t: v.to(self.device) for t, v in all_labels.items()}
            self.optimizer.zero_grad()
            pred, aux = self.model(skel)
            ld = self.criterion(pred, all_labels, aux)
            ld["total"].backward()
            if self.grad_clip > 0: torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            total += ld["total"].item()
            for k in ["main","aux","corr","prior","gate"]:
                if k in ld: parts[k] += ld[k].item()
            if bi % self.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                gates = aux.get("gates", torch.zeros(1))
                ps = " ".join(f"{k}={parts[k]/max(1,bi+1):.3f}" for k in sorted(parts))
                print(f"  Ep {epoch:3d} [{bi:2d}/{nb}] loss={ld['total'].item():.4f} ({ps}) gate_m={gates.mean().item():.3f} lr={lr:.2e}")
        return total / nb

    def validate_epoch(self, epoch):
        self.model.eval(); total = 0.0; ap = defaultdict(list); al = defaultdict(list)
        with torch.no_grad():
            for skel, labels, _ in self.val_loader:
                skel = skel.to(self.device); lg = {t: v.to(self.device) for t, v in labels.items()}
                pred, _ = self.model(skel)
                ld = self.val_mse(pred, lg); total += ld["total"].item()
                for t in self.tasks:
                    if t in pred: ap[t].append(pred[t].cpu().numpy())
                    if t in labels: al[t].append(lg[t].cpu().numpy())
        mp, ml = {}, {}
        for t in self.tasks:
            if t in ap:
                p = np.concatenate(ap[t],0); l = np.concatenate(al[t],0)
                if t in self.label_stats:
                    m, s = self.label_stats[t]["mean"], self.label_stats[t]["std"]
                    mp[t] = p * s + m; ml[t] = l * s + m
                else: mp[t] = p; ml[t] = l
        metrics = compute_metrics(mp, ml, tasks=self.tasks)
        self.writer.add_scalar("Loss/val", total/len(self.val_loader), epoch)
        gm = self.model.encoder.gate_module.get_gate_values()
        self.writer.add_histogram("Gate/values", gm, epoch)
        return total/len(self.val_loader), metrics

    def train(self):
        for epoch in range(self.epochs):
            t0 = time.time(); tl = self.train_epoch(epoch); vl, vm = self.validate_epoch(epoch)
            self.scheduler.step(); elapsed = time.time()-t0
            am = vm.get("_average",{}); lr = self.optimizer.param_groups[0]["lr"]
            gates = self.model.encoder.gate_module.get_gate_values()
            top3 = gates.argsort(descending=True)[:3].tolist()
            print(f"Ep {epoch:3d} | tr={tl:.4f} val={vl:.4f} | MAE={am.get('mae',float('nan')):.3f} R={am.get('pearson_r',float('nan')):.3f} | top_gates={top3} | {elapsed:.1f}s")
            is_best = vl < self.best_val_loss
            if is_best: self.best_val_loss = vl; self.best_epoch = epoch; self.epochs_no_improve = 0; self._save(epoch, True)
            else: self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience: break
        print(f"\nDone! Best: ep {self.best_epoch} val={self.best_val_loss:.4f}")
        self._print_gates()
        self.writer.close()

    def _save(self, ep, best=False):
        ck = {"epoch":ep,"model_state_dict":self.model.state_dict(),"optimizer":self.optimizer.state_dict(),"best_val":self.best_val_loss,"config":self.config,"label_stats":self.label_stats}
        if best: torch.save(ck, self.output_dir/"best_model.pt")
        torch.save(ck, self.output_dir/"last_model.pt")

    def _print_gates(self):
        gates = self.model.encoder.gate_module.get_gate_values()
        tgs = self.model.encoder.splitter.n_time_groups
        jns = list(self.model.encoder.splitter.joint_groups.keys())
        ranks = self.model.encoder.gate_module.get_gate_rankings()
        print("\nGate Analysis:")
        for rank, idx in enumerate(ranks):
            g = gates[idx].item(); bar = "#"*int(g*20)+"-"*(20-int(g*20))
            print(f"  #{rank+1:2d} t={idx//len(jns)} {jns[idx%len(jns)]:12s} g={g:.3f} [{bar}]")

    def test(self, loader, ckpt=None):
        if ckpt: self.model.load_state_dict(torch.load(ckpt, map_location=self.device)["model_state_dict"])
        self.model.eval(); ap=defaultdict(list); al=defaultdict(list)
        with torch.no_grad():
            for skel, labels, _ in loader:
                skel=skel.to(self.device); lg={t:v.to(self.device) for t,v in labels.items()}
                pred,_=self.model(skel)
                for t in self.tasks:
                    if t in pred: ap[t].append(pred[t].cpu().numpy())
                    if t in labels: al[t].append(lg[t].cpu().numpy())
        mp,ml={},{}
        for t in self.tasks:
            if t in ap:
                p=np.concatenate(ap[t],0); l=np.concatenate(al[t],0)
                if t in self.label_stats: m,s=self.label_stats[t]["mean"],self.label_stats[t]["std"]; mp[t]=p*s+m; ml[t]=l*s+m
                else: mp[t]=p; ml[t]=l
        metrics=compute_metrics(mp,ml,tasks=self.tasks)
        print("\nTest metrics:"); print(format_metrics(metrics))
        return metrics


def main():
    p=argparse.ArgumentParser(description="Step 4: 训练融合模型")
    p.add_argument("--config",default="configs/fused.yaml"); p.add_argument("--device",default=None)
    p.add_argument("--test_only",action="store_true"); p.add_argument("--checkpoint",default=None)
    p.add_argument("--batch_size",type=int,default=None); p.add_argument("--lr",type=float,default=None)
    p.add_argument("--epochs",type=int,default=None); p.add_argument("--output_dir",default=None)
    p.add_argument("--seed",type=int,default=None)
    args=p.parse_args()

    config=load_config(args.config)
    if args.batch_size: config["training"]["batch_size"]=args.batch_size
    if args.lr: config["training"]["lr"]=args.lr
    if args.epochs: config["training"]["epochs"]=args.epochs
    seed=args.seed or config["experiment"]["seed"]; set_seed(seed)
    device=args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    dc=config["data"]; tasks=dc["tasks"]
    pdir=str(PROJECT_ROOT/dc["processed_dir"]); mpath=str(PROJECT_ROOT/dc["metadata_path"])
    sdir=str(PROJECT_ROOT/dc["splits_dir"]); aug=config.get("augmentation",{}); norm=dc.get("normalize_labels",True)
    td=JumpRopeDataset(split_file=str(Path(sdir)/"train.json"), metadata_path=mpath, processed_dir=pdir, tasks=tasks, augment=True, augment_config=aug, normalize_labels=norm)
    ls=td.get_label_stats()
    vd=JumpRopeDataset(split_file=str(Path(sdir)/"val.json"), metadata_path=mpath, processed_dir=pdir, tasks=tasks, augment=False, normalize_labels=norm, label_stats=ls)
    tsd=JumpRopeDataset(split_file=str(Path(sdir)/"test.json"), metadata_path=mpath, processed_dir=pdir, tasks=tasks, augment=False, normalize_labels=norm, label_stats=ls)

    B=config["training"]["batch_size"]; nw=config["training"].get("num_workers",2)
    tl=DataLoader(td,batch_size=B,shuffle=True,num_workers=nw,pin_memory=True,collate_fn=collate_fn,persistent_workers=(nw>0))
    vl=DataLoader(vd,batch_size=B,shuffle=False,num_workers=nw,pin_memory=True,collate_fn=collate_fn,persistent_workers=(nw>0))
    testl=DataLoader(tsd,batch_size=B,shuffle=False,num_workers=nw,pin_memory=True,collate_fn=collate_fn)

    # Build model
    ec=config["model"]["encoder"]; gc=config["model"]["gate"]; dcc=config["model"]["decoupling"]; rc=config["model"]["regressor"]
    be=BaseEncoder(in_channels=ec.get("in_channels",3),embed_dim=ec.get("embed_dim",64),latent_dim=ec.get("latent_dim",256),temporal_stride=ec.get("temporal_stride",6),num_temporal_layers=ec.get("num_temporal_layers",3),num_spatial_layers=ec.get("num_spatial_layers",2),temporal_kernel_size=ec.get("temporal_kernel_size",5),dropout=ec.get("dropout",0.1))
    ge=GatedEncoder(be,n_time_groups=gc.get("n_time_groups",6),gate_temperature=gc.get("temperature",5.0),gate_alpha=gc.get("alpha",0.01),gate_ema_momentum=gc.get("ema_momentum",0.99))
    dec=DecouplingHead(latent_dim=dcc.get("latent_dim",256),sub_dims=tuple(dcc.get("sub_dims",[85,85,86])),hidden_dim=dcc.get("hidden_dim",64),dropout=dcc.get("dropout",0.1))
    reg=MultiTaskRegressor(latent_dim=rc.get("latent_dim",256),hidden_dim=rc.get("hidden_dim",256),tasks=tasks,num_shared_layers=rc.get("num_shared_layers",2),use_uncertainty=rc.get("use_uncertainty",False),dropout=rc.get("dropout",0.1))
    model=FusedModel(ge,dec,reg)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    opt=optim.AdamW(model.parameters(),lr=config["training"]["lr"],weight_decay=config["training"]["weight_decay"])

    od=args.output_dir or config["experiment"]["output_dir"]
    od=f"{od}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(od,exist_ok=True)
    with open(os.path.join(od,"config.yaml"),"w",encoding="utf-8") as f: yaml.dump(config,f,allow_unicode=True,default_flow_style=False)

    trainer=FusedTrainer(model,tl,vl,opt,config,od,device,tasks,ls)
    if args.test_only: trainer.test(testl,args.checkpoint or os.path.join(od,"best_model.pt"))
    else: trainer.train(); trainer.test(testl,os.path.join(od,"best_model.pt"))

if __name__=="__main__": main()
