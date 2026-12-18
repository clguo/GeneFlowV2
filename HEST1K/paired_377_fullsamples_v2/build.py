from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,hashlib,json,os
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from openslide import OpenSlide,OpenSlideCache
from scipy import sparse

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'organ8_377_v1'
DATA=ROOT.parent/'data'
MIN_COUNTS=50
MIN_GENES=20
SHARD_SIZE=2048

def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,path)

def genes():
    b=(SOURCE/'genes.txt').read_bytes();g=b.decode().splitlines();sha=hashlib.sha256(b).hexdigest()
    assert len(g)==len(set(g))==377
    assert sha==json.loads((SOURCE/'config.json').read_text())['gene_file_sha256']
    return g,sha

def candidate(sid,backed=None):
    a=ad.read_h5ad(SOURCE/'candidates'/sid/'rna_candidates.h5ad',backed=backed)
    g,sha=genes();assert list(a.var_names)==g and a.uns['gene_file_sha256']==sha
    assert a.obs_names.is_unique and all(x==f'{sid}::{c}' for x,c in zip(a.obs_names,a.obs.original_cell_id))
    return a

def masks(rgb):
    r=rgb[:,:,0].astype(np.int16);g=rgb[:,:,1].astype(np.int16);b=rgb[:,:,2].astype(np.int16)
    total=r+g+b;spread=np.maximum(np.maximum(r,g),b)-np.minimum(np.minimum(r,g),b)
    return ((spread>=15)&(total>=75)&(total<=705)),(total>735),(total<60)

def full_qc(rgb):
    tissue,white,dark=masks(rgb);h,w=tissue.shape
    center=tissue[h//2-16:h//2+16,w//2-16:w//2+16]
    gray=(rgb[:,:,0].astype(np.float32)+rgb[:,:,1]+rgb[:,:,2])/3
    values=(float(tissue.mean()),float(center.mean()),float(white.mean()),float(dark.mean()),float(gray.std()))
    ok=values[0]>=.60 and values[1]>=.40 and values[2]<=.30 and values[3]<=.05 and values[4]>=8
    return ok,values

def integral_means(mask,x0,y0,x1,y1):
    summed=np.zeros((mask.shape[0]+1,mask.shape[1]+1),dtype=np.uint32)
    summed[1:,1:]=mask.cumsum(axis=0,dtype=np.uint32).cumsum(axis=1,dtype=np.uint32)
    # Signed arithmetic avoids unsigned intermediate subtraction wraparound.
    area=(x1-x0)*(y1-y0)
    values=summed[y1,x1].astype(np.int64)-summed[y0,x1].astype(np.int64)-summed[y1,x0].astype(np.int64)+summed[y0,x0].astype(np.int64)
    return values/area

def qc(sid):
    a=candidate(sid,backed='r');o=a.obs.copy();a.file.close()
    qualified=(o.core_counts.to_numpy()>=MIN_COUNTS)&(o.core_genes.to_numpy()>=MIN_GENES)
    indices=np.flatnonzero(qualified);o=o.iloc[indices].copy()
    with OpenSlide(str(DATA/'wsis'/f'{sid}.tif')) as w:
        mpp=float(o.source_mpp.iloc[0]);level=w.get_best_level_for_downsample(1.0/mpp)
        rgb=np.asarray(w.read_region((0,0),level,w.level_dimensions[level]).convert('RGB'))
        sx=w.dimensions[0]/rgb.shape[1];sy=w.dimensions[1]/rgb.shape[0]
    x0=np.clip(np.floor(o.crop_x0.to_numpy()/sx).astype(int),0,rgb.shape[1]-1)
    y0=np.clip(np.floor(o.crop_y0.to_numpy()/sy).astype(int),0,rgb.shape[0]-1)
    x1=np.clip(np.ceil(o.crop_x1.to_numpy()/sx).astype(int),x0+1,rgb.shape[1])
    y1=np.clip(np.ceil(o.crop_y1.to_numpy()/sy).astype(int),y0+1,rgb.shape[0])
    tissue,white,dark=masks(rgb);del rgb
    tf=integral_means(tissue,x0,y0,x1,y1);wf=integral_means(white,x0,y0,x1,y1);df=integral_means(dark,x0,y0,x1,y1)
    cx=o.he_x.to_numpy()/sx;cy=o.he_y.to_numpy()/sy
    # Central physical window about 8 microns wide, matching 32 output pixels.
    halfx=4/(mpp*sx);halfy=4/(mpp*sy)
    cx0=np.clip(np.floor(cx-halfx).astype(int),0,tissue.shape[1]-1);cy0=np.clip(np.floor(cy-halfy).astype(int),0,tissue.shape[0]-1)
    cx1=np.clip(np.ceil(cx+halfx).astype(int),cx0+1,tissue.shape[1]);cy1=np.clip(np.ceil(cy+halfy).astype(int),cy0+1,tissue.shape[0])
    cf=integral_means(tissue,cx0,cy0,cx1,cy1)
    keep=(tf>=.60)&(cf>=.40)&(wf<=.30)&(df<=.05)
    result=pd.DataFrame({'candidate_row':indices[keep],'pair_id':o.index.to_numpy()[keep],'thumbnail_tissue_fraction':tf[keep],'thumbnail_center_tissue_fraction':cf[keep]})
    result.to_parquet(ROOT/'qc'/f'{sid}.parquet',index=False)
    report={'sample_id':sid,'rna_qualified':len(o),'image_prescreen_qualified':len(result),'level':level,'scale_x':sx,'scale_y':sy,'organ':str(o.organ.iloc[0])}
    dump(ROOT/'qc'/f'{sid}.json',report);print(json.dumps(report),flush=True)

def plan(exclude_samples=()):
    if (ROOT/'build_config.json').exists():
        raise RuntimeError('Cohort already frozen; use a new directory to change sample inclusion')
    sids=(SOURCE/'sample_ids.txt').read_text().splitlines()
    excluded=set(exclude_samples)
    if not excluded<=set(sids):raise ValueError('Unknown excluded sample')
    selected=[s for s in sids if s not in excluded]
    if not selected:raise ValueError('Empty cohort')
    previous=ROOT.parent/'paired_1m_377_v1'
    import shutil
    reports=[]
    for sid in selected:
        for suffix in ['.json','.parquet']:
            shutil.copy2(previous/'qc'/f'{sid}{suffix}',ROOT/'qc'/f'{sid}{suffix}')
        reports.append(json.loads((ROOT/'qc'/f'{sid}.json').read_text()))
    g,sha=genes();(ROOT/'genes.txt').write_bytes((SOURCE/'genes.txt').read_bytes())
    (ROOT/'sample_ids.txt').write_text('\n'.join(selected)+'\n')
    pd.DataFrame(reports).to_csv(ROOT/'sample_capacity.csv',index=False)
    cfg={'status':'planned','n_genes':377,'gene_file_sha256':sha,
         'sample_ids':selected,'excluded_sample_ids':sorted(excluded),
         'sample_selection':'All available sources with the fixed common 377-gene panel'+
            ('; whole samples excluded for dataset scale: '+', '.join(sorted(excluded)) if excluded else ''),
         'cell_selection':'Every cell passing the existing uniform RNA, geometry, crop-boundary, thumbnail and full-resolution image QC; no cell subsampling, per-sample quotas, balancing or target-count stopping.',
         'target_pairs':None,'prescreen_pairs':sum(r['image_prescreen_qualified'] for r in reports),
         'min_core_counts':MIN_COUNTS,'min_core_genes':MIN_GENES,'qv_min':20,
         'image_format':'Lossless RGB uint8 in HDF5, LZF compression, 256x256',
         'physical_field_um':64,'image_qc':{'tissue_fraction_min':.60,'center_tissue_fraction_min':.40,'white_fraction_max':.30,'dark_fraction_max':.05,'gray_std_min':8},
         'qc_provenance':'Unchanged QC thresholds and prescreen files from paired_1m_377_v1; only quota sampling removed.',
         'split':'unassigned; do not randomly split neighboring cells for evaluation',
         'registration':'Uses original HEST alignment; no independent biological registration ground truth.'}
    dump(ROOT/'build_config.json',cfg)
    print(json.dumps(cfg,indent=2),flush=True)

def export(sid):
    cfg=json.loads((ROOT/'build_config.json').read_text());assert sid in cfg['sample_ids']
    out=ROOT/'shards'/sid;out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():
        report=json.loads((out/'summary.json').read_text());assert report['selection']=='all_qc_pass'
        assert report['examined']==json.loads((ROOT/'qc'/f'{sid}.json').read_text())['image_prescreen_qualified']
        print(sid,'already exported',report['pairs'],flush=True);return
    if list(out.glob('shard_*')):raise RuntimeError(f'{sid}: incomplete previous export; inspect before recovery')
    a=candidate(sid);q=pd.read_parquet(ROOT/'qc'/f'{sid}.parquet')
    assert np.array_equal(a.obs_names[q.candidate_row.to_numpy()],q.pair_id.to_numpy())
    coords=a.obs.iloc[q.candidate_row.to_numpy()]
    order=np.lexsort((coords.crop_x0.to_numpy()//256,coords.crop_y0.to_numpy()//256));g,sha=genes();accepted=0;examined=0;rejected=0;shard=-1;f=None;records=[];global_records=[];image_buffer=[];count_buffer=[];rejected_records=[]
    def close_shard():
        nonlocal f,records,global_records,image_buffer,count_buffer
        if f is None:return
        n=len(records)
        f['images'][:n]=np.stack(image_buffer)
        f['counts'][:n]=np.stack(count_buffer)
        for name in ['pair_id','image_sha256','rna_sha256']:f[name][:n]=[r[name].encode() for r in records]
        for name in ['images','counts','pair_id','image_sha256','rna_sha256']:f[name].resize(n,axis=0)
        f.attrs['n_pairs']=n;f.flush();f.close()
        temp=out/f'shard_{shard:04d}.h5.tmp';os.replace(temp,out/f'shard_{shard:04d}.h5')
        frame=pd.DataFrame(records);frame.to_parquet(out/f'shard_{shard:04d}.parquet',index=False)
        global_records.extend(records);records=[];image_buffer=[];count_buffer=[];f=None
    try:
        with OpenSlide(str(DATA/'wsis'/f'{sid}.tif')) as w:
            w.set_cache(OpenSlideCache(256*1024*1024))
            def render(wi):
                row=int(q.candidate_row.iloc[wi]);r=a.obs.iloc[row]
                native=int(r.crop_x1-r.crop_x0)
                im=w.read_region((int(r.crop_x0),int(r.crop_y0)),0,(native,native)).convert('RGB')
                im=np.asarray(im.resize((256,256),resample=Image.Resampling.LANCZOS),dtype=np.uint8)
                ok,metrics=full_qc(im)
                return im,ok,metrics
            # Traverse every prescreen candidate in deterministic spatial order, with no target count.
            for start in range(0,len(order),4096):
                window=order[start:start+4096]
                inds=q.candidate_row.to_numpy()[window]
                coords=a.obs.iloc[inds]
                spatial=np.lexsort((coords.crop_x0.to_numpy()//256,coords.crop_y0.to_numpy()//256))
                with ThreadPoolExecutor(max_workers=4) as pool:
                    rendered=list(pool.map(render,window[spatial]))
                for wi,(im,ok,metrics) in zip(window[spatial],rendered):
                    row=int(q.candidate_row.iloc[wi]);r=a.obs.iloc[row];pair_id=str(a.obs_names[row]);examined+=1
                    if not ok:
                        rejected+=1
                        rejected_records.append(dict(pair_id=pair_id,candidate_row=row,tissue_fraction=metrics[0],center_tissue_fraction=metrics[1],white_fraction=metrics[2],dark_fraction=metrics[3],gray_std=metrics[4]))
                        continue
                    if f is None:
                        shard+=1;f=h5py.File(out/f'shard_{shard:04d}.h5.tmp','w')
                        f.create_dataset('images',shape=(SHARD_SIZE,256,256,3),maxshape=(SHARD_SIZE,256,256,3),dtype='u1',chunks=(1,256,256,3),compression='lzf')
                        f.create_dataset('counts',shape=(SHARD_SIZE,377),maxshape=(SHARD_SIZE,377),dtype='<u4',chunks=(128,377),compression='lzf')
                        for key,size in [('pair_id',128),('image_sha256',64),('rna_sha256',64)]:f.create_dataset(key,shape=(SHARD_SIZE,),maxshape=(SHARD_SIZE,),dtype=f'S{size}')
                        f.create_dataset('gene_names',data=np.array(g,dtype=h5py.string_dtype('utf-8')))
                        f.attrs['gene_file_sha256']=sha;f.attrs['sample_id']=sid;f.attrs['rna_values']='raw Q20 counts, common 377 genes'
                    count=np.asarray(a.X[row].toarray().ravel(),dtype='<u4')
                    ihash=hashlib.sha256(im.tobytes()).hexdigest();rhash=hashlib.sha256(count.tobytes()).hexdigest();idx=len(records)
                    assert len(pair_id.encode())<=128 and int(count.sum())==int(r.core_counts)
                    image_buffer.append(im);count_buffer.append(count)
                    rec={k:(v.item() if isinstance(v,np.generic) else v) for k,v in r.items()}
                    rec.update(pair_id=pair_id,candidate_row=row,image_shard=str(Path('shards')/sid/f'shard_{shard:04d}.h5'),shard_row=idx,image_sha256=ihash,rna_sha256=rhash,tissue_fraction=metrics[0],center_tissue_fraction=metrics[1],white_fraction=metrics[2],dark_fraction=metrics[3],gray_std=metrics[4],split='unassigned')
                    records.append(rec);accepted+=1
                    if len(records)==SHARD_SIZE:close_shard();print(sid,'accepted',accepted,'examined',examined,'/',len(q),flush=True)
            close_shard()
        assert examined==len(q) and accepted+rejected==examined
        assert accepted>0, f'{sid}: no cells passed QC'
        pd.DataFrame(rejected_records,columns=['pair_id','candidate_row','tissue_fraction','center_tissue_fraction','white_fraction','dark_fraction','gray_std']).to_parquet(out/'rejected_full_resolution_qc.parquet',index=False)
        pd.DataFrame(global_records).to_parquet(out/'manifest.parquet',index=False)
        dump(out/'summary.json',{'sample_id':sid,'selection':'all_qc_pass','pairs':accepted,'examined':examined,'rejected_full_resolution_qc':rejected,'shards':shard+1,'gene_file_sha256':sha})
        print(sid,'COMPLETE',accepted,flush=True)
    finally:
        if f is not None:f.close()

def finalize():
    cfg=json.loads((ROOT/'build_config.json').read_text());g,sha=genes();frames=[];matrices=[]
    for sid in cfg['sample_ids']:
        report=json.loads((ROOT/'shards'/sid/'summary.json').read_text());n=report['pairs']
        assert report['selection']=='all_qc_pass' and report['examined']==n+report['rejected_full_resolution_qc']
        assert report['examined']==json.loads((ROOT/'qc'/f'{sid}.json').read_text())['image_prescreen_qualified']
        m=pd.read_parquet(ROOT/'shards'/sid/'manifest.parquet');assert len(m)==n
        a=candidate(sid);assert np.array_equal(a.obs_names[m.candidate_row.to_numpy()],m.pair_id.to_numpy())
        matrices.append(a.X[m.candidate_row.to_numpy()].tocsr());frames.append(m);del a
    manifest=pd.concat(frames,ignore_index=True);manifest.insert(0,'rna_row',np.arange(len(manifest),dtype=np.int64))
    assert manifest.pair_id.is_unique
    total=len(manifest)
    matrix=sparse.vstack(matrices,format='csr');assert matrix.shape==(total,377)
    obs=manifest.set_index('pair_id');a=ad.AnnData(X=matrix,obs=obs,var=pd.DataFrame(index=pd.Index(g,name='gene_name')))
    a.uns['gene_file_sha256']=sha;a.uns['rna_values']='raw Q20 integer counts on fixed common 377 genes';a.uns['image_storage']='image_shard + shard_row relative to this dataset directory';a.uns['normalization']='Optional log1p(10000 * counts / common377_total); raw counts are retained in X';a.uns['split']='unassigned'
    a.write_h5ad(ROOT/'rna.tmp.h5ad',compression='gzip');os.replace(ROOT/'rna.tmp.h5ad',ROOT/'rna.h5ad')
    manifest.to_parquet(ROOT/'manifest.parquet',index=False)
    class_counts=manifest.groupby(['organ_id','organ'],observed=True).size().reset_index(name='pairs');class_counts.to_csv(ROOT/'class_counts.csv',index=False)
    dump(ROOT/'dataset_summary.json',{'status':'exported_pending_independent_validation','selection':'all_qc_pass_within_selected_samples','pairs':total,'genes':377,'gene_file_sha256':sha,'samples':int(manifest.sample_id.nunique()),'organs':class_counts.to_dict('records'),'rna':'rna.h5ad','manifest':'manifest.parquet','image_format':'lossless RGB HDF5 shards','split':'unassigned','physical_field_um':64})
    print(class_counts.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['qc','plan','export','finalize']);p.add_argument('--sample-id');p.add_argument('--exclude-sample',action='append',default=[]);args=p.parse_args()
    if args.stage in ['qc','export']:
        if args.sample_id is None:p.error('--sample-id required')
        globals()[args.stage](args.sample_id)
    elif args.stage=='plan':plan(args.exclude_sample)
    else:globals()[args.stage]()
