#!/usr/bin/env python3
"""Binary erythema classification from existing patch metadata.
(Copied unchanged from XXXX-5 code/skin_init/disease_resnet_classifier/train_resnet_calibrated.py;
the same trainer produced every existing ResNet arm.)
Usage:
 python train_resnet.py --data_root /XXXX-31/XXXX-11/XXXX-1/oct_NIH/disease_patches --out XXXX-27/XXXX-1/skin_init/disease_resnet_classifier/out
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from torch.nn import BCEWithLogitsLoss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2 as T
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
class PatchDataset(Dataset):
    def __init__(self, rows, root, train=False, size=224):
        self.rows, self.root = rows, Path(root)
        weights = ResNet18_Weights.DEFAULT
        # No flips/color jitter: avoid changing disease-related chromatic signal.
        self.transform = T.Compose([
            T.ToImage(), T.ToDtype(torch.float32, scale=True),
            T.Resize((size, size), antialias=True),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.root / row['image']) as im:
            x = self.transform(im.convert('RGB'))
        return x, torch.tensor(float(row['label']), dtype=torch.float32), idx
def read_splits(root):
    with open(Path(root) / 'XXXX-34', newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'image', 'label', 'split', 'patient_id'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'XXXX-34 missing required columns: {required}')
    splits = {s: [r for r in rows if r['split'].strip() == s]
              for s in ('train', 'val', 'test')}
    for s, rr in splits.items():
        if not rr:
            raise ValueError(f'Empty {s} split')
        print(f'{s}: {len(rr)} patches, {len(set(r["patient_id"] for r in rr))} patients, '
              f'labels={dict(Counter(int(r["label"]) for r in rr))}')
    patients = {s: {r['patient_id'] for r in rr} for s, rr in splits.items()}
    for a, b in [('train','val'),('train','test'),('val','test')]:
        assert patients[a].isdisjoint(patients[b]), f'Patient leakage between {a} and {b}'
    return splits
def predict(model, loader, device):
    model.eval()
    ys, ps, idxs = [], [], []
    with torch.inference_mode():
        for x, y, idx in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x).flatten()
            ps.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            ys.extend(y.numpy().tolist())
            idxs.extend(idx.numpy().tolist())
    return np.asarray(ys, dtype=int), np.asarray(ps), np.asarray(idxs)
def calibrate_probabilities(calibrator, p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def evaluate(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    safe = lambda a,b: float(a/b) if b else None
    result = dict(n=len(y), threshold=float(threshold), TP=int(tp), TN=int(tn),
                  FP=int(fp), FN=int(fn), TPR_recall_sensitivity=safe(tp,tp+fn),
                  FPR=safe(fp,fp+tn), TNR_specificity=safe(tn,tn+fp),
                  FNR=safe(fn,fn+tp), precision=safe(tp,tp+fp),
                  accuracy=float(accuracy_score(y,pred)),
                  balanced_accuracy=float(balanced_accuracy_score(y,pred)))
    result['auroc'] = float(roc_auc_score(y,p)) if len(np.unique(y)) == 2 else None
    result['auprc'] = float(average_precision_score(y,p)) if len(np.unique(y)) == 2 else None
    return result
def save_curves(history, out):
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(history['train_loss'], label='Train BCE')
    ax.plot(history['val_loss'], label='Validation BCE')
    ax.set(xlabel='Epoch', ylabel='Loss', title='Training and validation loss')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'loss.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(history['val_auroc'], label='Val AUROC')
    ax.plot(history['val_auprc'], label='Val AUPRC')
    ax.set(xlabel='Epoch', ylabel='Score', title='Validation metrics', ylim=(0,1))
    ax.legend(); fig.tight_layout(); fig.savefig(out/'val_metrics.png', dpi=160); plt.close(fig)
def save_eval_plots(y,p,out,prefix,threshold):
    fig, ax = plt.subplots(figsize=(5,4))
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y,p)
        ax.plot(fpr,tpr,label=f'AUROC={roc_auc_score(y,p):.3f}')
    ax.plot([0,1],[0,1],'--',color='gray')
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title=f'{prefix} ROC')
    ax.legend() if len(np.unique(y)) == 2 else None
    fig.tight_layout(); fig.savefig(out/f'{prefix}_roc.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5,4))
    if len(np.unique(y)) == 2:
        prec, rec, _ = precision_recall_curve(y,p)
        ax.plot(rec,prec,label=f'AUPRC={average_precision_score(y,p):.3f}')
        ax.legend()
    ax.set(xlabel='Recall',ylabel='Precision',title=f'{prefix} precision-recall',xlim=(0,1),ylim=(0,1))
    fig.tight_layout(); fig.savefig(out/f'{prefix}_pr.png',dpi=160); plt.close(fig)
    cm = confusion_matrix(y,p>=threshold,labels=[0,1])
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='black',fontsize=15)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Healthy','Erythema'],
           yticklabels=['Healthy','Erythema'],xlabel='Predicted',ylabel='Actual',title=f'{prefix} confusion matrix')
    fig.tight_layout(); fig.savefig(out/f'{prefix}_confusion.png',dpi=160); plt.close(fig)
def save_predictions(rows, idx, y, p, threshold, path):
    with open(path,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['image','patient_id','source_photo','body_region','true_label','prob_erythema','pred_label'])
        for j,yt,pr in zip(idx,y,p):
            r=rows[int(j)]
            w.writerow([r['image'],r['patient_id'],r.get('source_photo',''),r.get('body_region',''),
                        int(yt),f'{pr:.6f}',int(pr>=threshold)])
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data_root',default='/XXXX-31/XXXX-11/XXXX-1/oct_NIH/disease_patches')
    parser.add_argument('--out',default='runs/resnet18')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--batch_size',type=int,default=32)
    parser.add_argument('--size',type=int,default=512)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--threshold',type=float,default=0.5)
    parser.add_argument('--no_pretrained',action='store_true')
    args=parser.parse_args()
    seed_all(args.seed)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    splits=read_splits(args.data_root)
    datasets={s:PatchDataset(r,args.data_root,train=(s=='train'),size=args.size)
              for s,r in splits.items()}
    counts=Counter(int(r['label']) for r in splits['train'])
    if counts[0]==0 or counts[1]==0:
        raise ValueError('Training split must contain both classes')
    weights=[1/counts[int(r['label'])] for r in splits['train']]
    sampler=WeightedRandomSampler(weights,num_samples=len(weights),replacement=True)
    loaders={s:DataLoader(ds,batch_size=args.batch_size,shuffle=False,
                          sampler=sampler if s=='train' else None,
                          num_workers=args.workers,pin_memory=torch.cuda.is_available())
             for s,ds in datasets.items()}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=resnet18(weights=None if args.no_pretrained else ResNet18_Weights.DEFAULT)
    model.fc=nn.Linear(model.fc.in_features,1)
    model=model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    train_criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.33, device=device))
    history={'train_loss':[],'val_loss':[],'val_auroc':[],'val_auprc':[]}
    best=-float('inf')
    for epoch in range(args.epochs):
        model.train(); running=0.; n=0
        for x,y,_ in loaders['train']:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss=train_criterion(model(x).flatten(),y)
            loss.backward(); optimizer.step()
            running+=loss.item()*len(y); n+=len(y)
        yv,pv,_=predict(model,loaders['val'],device)
        probs = torch.tensor(pv, dtype=torch.float32).clamp(1e-7, 1 - 1e-7)
        logits = torch.logit(probs)
        targets = torch.tensor(yv, dtype=torch.float32)
        # Weighted BCE loss
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.33))
        val_loss = criterion(logits, targets).item()
        # BCE calculated on all val patches, without sampling or thresholding
        #val_loss=float(nn.functional.binary_cross_entropy(torch.tensor(pv, dtype=torch.float32).clamp(1e-7,1-1e-7),torch.tensor(yv,dtype=torch.float32), pos_weight = 2.33).item())
        val_metrics=evaluate(yv,pv,args.threshold)
        history['train_loss'].append(running/n)
        history['val_loss'].append(val_loss)
        history['val_auroc'].append(val_metrics['auroc'] if val_metrics['auroc'] is not None else float('nan'))
        history['val_auprc'].append(val_metrics['auprc'] if val_metrics['auprc'] is not None else float('nan'))
        score=val_metrics['auroc'] if val_metrics['auroc'] is not None else -val_loss
        print(f'Epoch {epoch+1:03d} train_BCE={running/n:.4f} val_BCE={val_loss:.4f} val_AUROC={val_metrics["auroc"]} val_AUPRC={val_metrics["auprc"]}')
        if score>best:
            best=score
            torch.save({'model':model.state_dict(),'epoch':epoch,'args':vars(args)},out/'best.pt')
        save_curves(history,out)
    checkpoint=torch.load(out/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model'])

    # Platt scaling: fit on validation predictions only, after model selection.
    y_cal, p_cal, _ = predict(model, loaders['val'], device)
    if len(np.unique(y_cal)) != 2:
        raise ValueError('Calibration requires both classes in validation')
    val_logits = np.log(np.clip(p_cal, 1e-6, 1 - 1e-6) /
                        (1 - np.clip(p_cal, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, max_iter=1000)
    calibrator.fit(val_logits, y_cal)

    results={}
    for s in ('val','test'):
        y,p,idx=predict(model,loaders[s],device)
        p=calibrate_probabilities(calibrator,p)
        results[s]=evaluate(y,p,args.threshold)
        save_eval_plots(y,p,out,s,args.threshold)
        save_predictions(splits[s],idx,y,p,args.threshold,out/f'{s}_predictions.csv')
        # Patient-level classification: max patch probability, any positive patch label.
        by_patient=defaultdict(lambda: {'y':[],'p':[]})
        for j,yt,pr in zip(idx,y,p):
            key=splits[s][int(j)]['patient_id']
            by_patient[key]['y'].append(int(yt)); by_patient[key]['p'].append(float(pr))
        py=np.asarray([max(v['y']) for v in by_patient.values()])
        pp=np.asarray([max(v['p']) for v in by_patient.values()])
        results[s+'_patient_max']=evaluate(py,pp,args.threshold)
        print(s,results[s])
        print(s+'_patient_max',results[s+'_patient_max'])
    with open(out/'metrics.json','w') as f:
        json.dump({'best_epoch':checkpoint['epoch']+1,'results':results,'history':history,
                   'platt_coef':calibrator.coef_.tolist(),
                   'platt_intercept':calibrator.intercept_.tolist()},f,indent=2)
    print('Saved results to',out)
if __name__=='__main__':
    main()
