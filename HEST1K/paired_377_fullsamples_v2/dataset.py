from pathlib import Path
from collections import OrderedDict
import hashlib,os
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class HestPairs(Dataset):
    def __init__(self,root,manifest='manifest.parquet',normalize_rna=True,max_open_shards=4):
        self.root=Path(root)
        blob=(self.root/'genes.txt').read_bytes()
        self.genes=blob.decode().splitlines();self.gene_sha=hashlib.sha256(blob).hexdigest()
        if len(self.genes)!=377 or len(set(self.genes))!=377:raise ValueError('Expected the fixed 377-gene vocabulary')
        self.rows=pd.read_parquet(self.root/manifest,columns=['pair_id','image_shard','shard_row','organ_id','organ','sample_id'])
        if not self.rows.pair_id.is_unique:raise ValueError('Duplicate pair IDs')
        self.normalize_rna=normalize_rna;self.max_open_shards=max_open_shards
        self._files=OrderedDict();self._pid=os.getpid()

    def __len__(self):return len(self.rows)

    def _open(self,path):
        if os.getpid()!=self._pid:
            self.close();self._pid=os.getpid()
        if path not in self._files:
            while len(self._files)>=self.max_open_shards:self._files.popitem(last=False)[1].close()
            f=h5py.File(self.root/path,'r')
            if f.attrs['gene_file_sha256']!=self.gene_sha or list(f['gene_names'].asstr()[:])!=self.genes:
                f.close();raise ValueError('Shard gene vocabulary/order mismatch')
            self._files[path]=f
        self._files.move_to_end(path)
        return self._files[path]

    def __getitem__(self,index):
        r=self.rows.iloc[index];f=self._open(r.image_shard);i=int(r.shard_row)
        if f['pair_id'].asstr()[i]!=r.pair_id:raise ValueError('RNA-image pair ID mismatch')
        image=f['images'][i];counts=f['counts'][i].astype(np.int64)
        rna=counts.astype(np.float32)
        if self.normalize_rna:rna=np.log1p(rna*(10000.0/max(1,int(counts.sum())))).astype(np.float32)
        return {'image':torch.from_numpy(image.copy()).permute(2,0,1).float().div(127.5).sub(1),'rna':torch.from_numpy(rna),'counts':torch.from_numpy(counts),'organ_id':int(r.organ_id),'organ':str(r.organ),'sample_id':str(r.sample_id),'pair_id':str(r.pair_id)}

    def close(self):
        for f in self._files.values():f.close()
        self._files.clear()

    def __getstate__(self):
        state=self.__dict__.copy();state['_files']=OrderedDict();return state

    def __del__(self):
        if hasattr(self,'_files'):self.close()
