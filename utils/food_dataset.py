import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode
from datasets import load_dataset
class FoodDataset(Dataset):
    def __init__(self, folder, split, size=224, augment=False):
        folder=Path(folder)
        self.config=json.loads((folder/'config.json').read_text())
        self.raw=load_dataset(self.config['repo'],revision=self.config['revision'])
        self.rows=[r for r in map(json.loads,(folder/'manifest.jsonl').read_text().splitlines()) if r['split']==split]
        self.size=size; self.augment=augment and split=='train'
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; ex=self.raw[r['source']][r['index']]
        im=ex['image'].convert('RGB'); mask=ex['label']
        if self.augment and torch.rand(1).item()<.5:
            im=F.hflip(im); mask=F.hflip(mask)
        im=F.resize(im,[self.size,self.size],InterpolationMode.BILINEAR,antialias=True)
        mask=F.resize(mask,[self.size,self.size],InterpolationMode.NEAREST)
        x=F.normalize(F.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
        y=torch.zeros(103,dtype=torch.float32)
        for k in r['ingredient_ids']: y[k-1]=1
        m=torch.from_numpy(np.array(mask,dtype=np.int64))
        return {'image':x,'labels':y,'mask':m,'id':str(r['source'])+':'+str(r['index'])}
def make_loader(folder,split,size=224,batch_size=16,seed=42):
    return DataLoader(FoodDataset(folder,split,size,augment=True),batch_size=batch_size,shuffle=split=='train',num_workers=0,generator=torch.Generator().manual_seed(seed))
