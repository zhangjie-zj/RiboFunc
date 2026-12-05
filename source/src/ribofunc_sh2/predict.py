"""Frozen SH2-only CPU inference."""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from .bundle import ModelBundle
from .io import assembly_mapping,fasta,qc_records,require,sha256,tsv,unique_groups,write_json


def aggregate(scores,groups: list[list[int]]) -> np.ndarray:
    result=np.zeros((len(groups),scores.shape[1]),dtype=np.float32)
    for i,indices in enumerate(groups):
        weight=np.float32(1/len(indices))
        for index in indices:result[i]+=np.asarray(scores[index])*weight
    return result


def score_table(path: Path,ids: list[str],ko_ids: list[str],scores,kind: str,top_k: int) -> None:
    fields=[kind,'rank','ko_id','presence_score','score_type']
    def rows():
        for i,sid in enumerate(ids):
            order=np.argsort(-scores[i],kind='stable')
            if top_k:order=order[:top_k]
            for rank,j in enumerate(order,1):
                yield {kind:sid,'rank':rank,'ko_id':ko_ids[j],'presence_score':float(scores[i,j]),
                       'score_type':'uncalibrated_KO_presence_score'}
    tsv(path,fields,rows())


def full_ko_tables(output: Path,ids: list[str],ko_ids: list[str],scores) -> list[dict[str,str]]:
    directory=output/'sequence_ko_scores'
    directory.mkdir()
    index=[]
    for i,sid in enumerate(ids):
        path=directory/f'sequence_{i+1:06d}.tsv'
        order=np.argsort(-scores[i],kind='stable')
        tsv(path,['ko_id','presence_score'],
            ({'ko_id':ko_ids[j],'presence_score':float(scores[i,j])} for j in order))
        index.append({'sequence_id':sid,'path':path.relative_to(output).as_posix()})
    tsv(output/'sequence_ko_scores_index.tsv',['sequence_id','path'],index)
    return index


def predict(bundle: ModelBundle,input_fasta: Path,output: Path,*,mapping_path: Path | None = None,
            threads: int = 2,batch_size: int = 4,top_k: int = 50,progress=None) -> dict:
    require(threads>0 and batch_size>0 and top_k>=0,'Positive threads/batch-size and nonnegative top-k required')
    output=output.resolve()
    require(not output.exists(),'Output exists; choose a new directory')
    require(not output.is_relative_to(bundle.root),'Prediction output must not modify the model bundle')
    records=fasta(input_fasta);accepted,rejected=qc_records(records,bundle.meta['qc'])
    mapping=assembly_mapping(mapping_path,[sid for sid,_ in records]) if mapping_path else None
    output.mkdir(parents=True,exist_ok=False)
    accepted_fields=['sequence_id','length','acgt_fraction','ambiguities_as_N']
    tsv(output/'accepted_sequences.tsv',accepted_fields,({k:r[k] for k in accepted_fields} for r in accepted))
    tsv(output/'rejected_sequences.tsv',['sequence_id','length','acgt_fraction','reason'],rejected)
    report={'software_version':'0.0.0','model_id':bundle.meta['model_id'],'model_manifest_sha256':sha256(bundle.root/'manifest.json'),
            'input_fasta_sha256':sha256(input_fasta),'engine':'SH2','accepted_sequences':len(accepted),'rejected_sequences':len(rejected),
            'ko_count':len(bundle.meta['ko_ids']),'probabilities_calibrated':False,'thresholded_calls':False,
            'score_type':'uncalibrated_KO_presence_score','assembly_aggregation':'exact_normalized_unique_mean' if mapping else None,
            'model_selection_or_training_run':False,'tsv_top_k':top_k or 'all','threads':threads,'batch_size':batch_size}
    if mapping_path:report['assembly_map_sha256']=sha256(mapping_path)
    if not accepted:
        report.update(status='no_sequences_passed_qc',inference_run=False)
        write_json(output/'prediction_report.json',report);return report
    if progress:progress(f'QC accepted={len(accepted)} rejected={len(rejected)}; running SH2')
    sequences=[r['sequence'] for r in accepted]
    import torch
    from .nn.models.model import RiboFuncEvo2
    torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
    payload=torch.load(io.BytesIO(bundle.read_checked('sh2.pt')),map_location='cpu',weights_only=True)
    require(payload['format']=='ribofunc-trial-sh2-v1' and payload['ko_ids']==bundle.meta['ko_ids'] and
            payload['model_settings']==bundle.meta['model_settings'],'SH2 weights/model/KO identity differs')
    model=RiboFuncEvo2(payload['model_settings'],payload['ko_ids']);model.load_state_dict(payload['state_dict'],strict=True);model.eval()
    n,k=len(accepted),len(bundle.meta['ko_ids'])
    with tempfile.TemporaryDirectory(prefix='work_',dir=output) as temp:
        arrays={name:np.memmap(Path(temp)/(name+'.bin'),mode='w+',dtype=np.float32,shape=(n,k)) for name in ['scores']}
        with torch.no_grad():
            for start in range(0,n,batch_size):
                batch=sequences[start:start+batch_size];lengths=[len(s) for s in batch]
                tokens=torch.zeros(len(batch),max(lengths),dtype=torch.long)
                for i,sequence in enumerate(batch):tokens[i,:len(sequence)]=torch.tensor([' ACGTN'.index(b) for b in sequence])
                mask=torch.arange(tokens.shape[1])[None]<torch.tensor(lengths)[:,None]
                p=model(tokens,mask).sigmoid().numpy()
                require(np.isfinite(p).all(),'Nonfinite SH2 predictions');arrays['scores'][start:start+len(batch)]=p
                if progress and ((start+len(batch))%128<batch_size or start+len(batch)==n):progress(f'SH2 sequences={start+len(batch)}/{n}')
        for a in arrays.values():a.flush()
        ids=[r['sequence_id'] for r in accepted];ko=np.asarray(bundle.meta['ko_ids'])
        np.savez_compressed(output/'sequence_scores.npz',**arrays,sequence_id=np.asarray(ids),ko=ko)
        score_table(output/'sequence_scores.tsv',ids,bundle.meta['ko_ids'],arrays['scores'],'sequence_id',top_k)
        report['full_ko_tables']=full_ko_tables(output,ids,bundle.meta['ko_ids'],arrays['scores'])
        if mapping:
            assembly_ids,groups,group_details=unique_groups(accepted,mapping)
            combined={name:aggregate(a,groups) for name,a in arrays.items()}
            np.savez_compressed(output/'assembly_scores.npz',**combined,assembly_id=np.asarray(assembly_ids),ko=ko)
            score_table(output/'assembly_scores.tsv',assembly_ids,bundle.meta['ko_ids'],combined['scores'],'assembly_id',top_k)
            tsv(output/'assembly_aggregation.tsv',list(group_details[0]),group_details)
            missing=sorted(set(mapping.values())-set(assembly_ids))
            tsv(output/'rejected_assemblies.tsv',['assembly_id','reason'],({'assembly_id':a,'reason':'no_sequence_passed_qc'} for a in missing))
            report.update(assemblies=len(assembly_ids),rejected_assemblies=len(missing))
        for a in arrays.values():a._mmap.close()
        arrays.clear()
    report.update(status='completed',inference_run=True,torch_version=str(torch.__version__),
                  numpy_version=str(np.__version__),engine='SH2',prediction_source='live_frozen_SH2_no_cached_predictions')
    write_json(output/'prediction_report.json',report)
    write_json(output/'artifact_hashes.json',{'files':{p.relative_to(output).as_posix():sha256(p)
               for p in sorted(output.rglob('*')) if p.is_file()}})
    return report
