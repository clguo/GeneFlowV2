from pathlib import Path
from collections import Counter
import argparse,hashlib,json
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image
from openslide import OpenSlide
import build

ROOT=Path(__file__).resolve().parent

def validate_sample(sid):
    m=pd.read_parquet(ROOT/'shards'/sid/'manifest.parquet')
    g,sha=build.genes();assert m.pair_id.is_unique
    a=build.candidate(sid)
    assert np.array_equal(a.obs_names[m.candidate_row.to_numpy()],m.pair_id.to_numpy())
    q=pd.read_parquet(ROOT/'qc'/f'{sid}.parquet')
    rejected=pd.read_parquet(ROOT/'shards'/sid/'rejected_full_resolution_qc.parquet')
    report=json.loads((ROOT/'shards'/sid/'summary.json').read_text())
    assert report['selection']=='all_qc_pass' and report['examined']==len(q)
    assert len(m)==report['pairs'] and len(rejected)==report['rejected_full_resolution_qc']
    accounted=pd.concat([m[['pair_id','candidate_row']],rejected[['pair_id','candidate_row']]],ignore_index=True)
    assert accounted.pair_id.is_unique and accounted.candidate_row.is_unique
    accounted=accounted.sort_values('candidate_row');expected=q.sort_values('candidate_row')
    assert np.array_equal(accounted.pair_id.to_numpy(),expected.pair_id.to_numpy())
    assert np.array_equal(accounted.candidate_row.to_numpy(),expected.candidate_row.to_numpy())
    def passes(frame):
        return (frame.tissue_fraction>=.60)&(frame.center_tissue_fraction>=.40)&(frame.white_fraction<=.30)&(frame.dark_fraction<=.05)&(frame.gray_std>=8)
    assert passes(m).all() and not passes(rejected).any()
    images_checked=0
    for path,rows in m.groupby('image_shard',sort=True):
        rows=rows.sort_values('shard_row');assert np.array_equal(rows.shard_row,np.arange(len(rows)))
        with h5py.File(ROOT/path,'r') as f:
            assert f.attrs['gene_file_sha256']==sha and list(f['gene_names'].asstr()[:])==g
            assert f['images'].shape==(len(rows),256,256,3) and f['images'].dtype==np.uint8
            assert np.array_equal(f['pair_id'].asstr()[:],rows.pair_id.to_numpy())
            counts=f['counts'][:];expect=a.X[rows.candidate_row.to_numpy()].toarray()
            assert np.array_equal(counts,expect)
            assert np.array_equal(counts.sum(axis=1),rows.core_counts.to_numpy())
            assert np.array_equal(np.count_nonzero(counts,axis=1),rows.core_genes.to_numpy())
            ih=f['image_sha256'].asstr()[:];rh=f['rna_sha256'].asstr()[:]
            assert np.array_equal(ih,rows.image_sha256.to_numpy()) and np.array_equal(rh,rows.rna_sha256.to_numpy())
            for i in range(len(rows)):
                assert hashlib.sha256(counts[i].astype('<u4').tobytes()).hexdigest()==rh[i]
            for start in range(0,len(rows),64):
                batch=f['images'][start:start+64]
                for j,im in enumerate(batch):assert hashlib.sha256(im.tobytes()).hexdigest()==ih[start+j]
                images_checked+=len(batch)
    rng=np.random.default_rng(73);spot=m.iloc[rng.choice(len(m),size=min(6,len(m)),replace=False)]
    with OpenSlide(str(build.DATA/'wsis'/f'{sid}.tif')) as w:
        for r in spot.itertuples(index=False):
            size=int(r.crop_x1-r.crop_x0)
            im=np.asarray(w.read_region((int(r.crop_x0),int(r.crop_y0)),0,(size,size)).convert('RGB').resize((256,256),Image.Resampling.LANCZOS),dtype=np.uint8)
            assert hashlib.sha256(im.tobytes()).hexdigest()==r.image_sha256
    # Independent Counter-based reconstruction from source molecules for six exported cells.
    by_id={str(r.original_cell_id):r for r in spot.itertuples(index=False)};raw={c:Counter() for c in by_id};locations={c:[] for c in by_id}
    for batch in pq.ParquetFile(build.DATA/'transcripts'/f'{sid}_transcripts.parquet').iter_batches(batch_size=500000,columns=['cell_id','feature_name','qv','he_x','he_y']):
        ids=pc.cast(batch.column(0),pa.string())
        sub=pa.Table.from_batches([batch]).filter(pc.is_in(ids,value_set=pa.array(list(by_id))))
        for c,gene,qv,x,y in zip(*(sub[k].to_pylist() for k in ['cell_id','feature_name','qv','he_x','he_y'])):
            c=c.decode() if isinstance(c,bytes) else str(c);gene=gene.decode() if isinstance(gene,bytes) else str(gene)
            if qv>=20 and gene in g:raw[c][gene]+=1;locations[c].append((x,y))
    source_checks=[]
    for cid,r in by_id.items():
        vec=np.array([raw[cid][gene] for gene in g],dtype='<u4')
        assert hashlib.sha256(vec.tobytes()).hexdigest()==r.rna_sha256
        xy=np.array(locations[cid]);inside=((xy[:,0]>=r.crop_x0)&(xy[:,0]<r.crop_x1)&(xy[:,1]>=r.crop_y0)&(xy[:,1]<r.crop_y1)).mean()
        source_checks.append({'pair_id':r.pair_id,'all_377_raw_counts_exact':True,'crop_pixels_exact':True,'fraction_core_transcripts_inside_crop':float(inside)})
    report={'sample_id':sid,'status':'passed','all_prescreen_candidates_accounted_for':True,'rejected_full_resolution_qc':len(rejected),'pairs':len(m),'all_image_hashes_checked':images_checked,'all_counts_match_source_candidates':True,'all_gene_names_and_order_checked':True,'source_spotchecks':source_checks,'gene_file_sha256':sha}
    build.dump(ROOT/'shards'/sid/'validation.json',report)
    print(sid,'VALIDATION PASS',len(m),flush=True)

def validate_final():
    cfg=json.loads((ROOT/'build_config.json').read_text());g,sha=build.genes()
    m=pd.read_parquet(ROOT/'manifest.parquet');total=len(m);assert total>0 and m.pair_id.is_unique
    assert np.array_equal(m.rna_row,np.arange(len(m)))
    a=ad.read_h5ad(ROOT/'rna.h5ad');assert a.shape==(total,377)
    assert list(a.var_names)==g and np.array_equal(a.obs_names,m.pair_id.to_numpy())
    assert a.uns['gene_file_sha256']==sha
    checked=0
    for sid in cfg['sample_ids']:
        report=json.loads((ROOT/'shards'/sid/'validation.json').read_text());assert report['status']=='passed' and report['all_prescreen_candidates_accounted_for']
        source=build.candidate(sid);rows=m[m.sample_id==sid];assert len(rows)==report['pairs']
        assert np.array_equal(source.obs_names[rows.candidate_row.to_numpy()],rows.pair_id.to_numpy())
        actual=a.X[rows.rna_row.to_numpy()];expected=source.X[rows.candidate_row.to_numpy()]
        assert (actual!=expected).nnz==0;checked+=len(rows)
    assert checked==total and set(m.sample_id)==set(cfg['sample_ids'])
    summary=json.loads((ROOT/'dataset_summary.json').read_text());summary['status']='complete_validated';summary['validation']={'all_pair_ids_unique':True,'all_selected_sample_prescreen_candidates_accounted_for':True,'no_cell_subsampling':True,'all_377_gene_columns_fixed':True,'all_shard_counts_and_images_checksums_verified':True,'all_merged_rna_counts_match_candidates':True,'raw_transcript_and_wsi_spotchecks':sum(min(6,int((m.sample_id==sid).sum())) for sid in cfg['sample_ids']),'source_registration_note':'Relies on provided HEST alignment; no independent biological ground truth registration.'}
    build.dump(ROOT/'dataset_summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sample-id');p.add_argument('--final',action='store_true');a=p.parse_args()
    if a.final:validate_final()
    elif a.sample_id:validate_sample(a.sample_id)
    else:p.error('Specify --sample-id or --final')
