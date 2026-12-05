"""Synthetic-only installation check; no real sequences or cached predictions shipped."""
from pathlib import Path
import numpy as np
from .predict import predict
from .io import require,write_json


def selftest(bundle,output: Path,threads: int=2,progress=None) -> dict:
    output=output.resolve()
    require(not output.exists() and not output.is_relative_to(bundle.root),'Choose a NEW self-test directory outside the bundle')
    bundle.verify(progress);output.mkdir(parents=True,exist_ok=False)
    # Deliberately synthetic sequences; duplicated DNA must have one assembly vote.
    s1='ACGT'*300;s2='GATTACA'*200
    fasta=output/'synthetic.fasta';mapping=output/'synthetic_map.tsv'
    fasta.write_text(f'>s1\n{s1}\n>s2\n{s2}\n>duplicate\n{s1}\n>bad\nACGT\n')
    mapping.write_text('sequence_id\tassembly_id\ns1\tA\ns2\tA\nduplicate\tA\nbad\tB\n')
    a=predict(bundle,fasta,output/'batch',mapping_path=mapping,threads=threads,batch_size=3,top_k=2,progress=progress)
    b=predict(bundle,fasta,output/'single',mapping_path=mapping,threads=threads,batch_size=1,top_k=2,progress=progress)
    require(a['accepted_sequences']==3 and a['rejected_sequences']==1 and a['assemblies']==1 and a['rejected_assemblies']==1,'QC/assembly count differs')
    with np.load(output/'batch/sequence_scores.npz') as x,np.load(output/'single/sequence_scores.npz') as y,\
         np.load(output/'batch/assembly_scores.npz') as z:
        require(x['scores'].shape==(3,9069),'SH2 output shape differs')
        require(np.allclose(x['scores'],y['scores'],rtol=1e-5,atol=1e-6),'Batch/padding invariance failed')
        require(np.array_equal(x['scores'][0],x['scores'][2]),'Duplicate sequence predictions differ')
        require(np.array_equal(z['scores'][0],np.float32(.5)*x['scores'][0]+np.float32(.5)*x['scores'][1]),'Unique aggregation differs')
        difference=float(np.max(np.abs(x['scores']-y['scores'])))
    result={'status':'passed','software_version':'0.0.0','engine':'SH2','scope':'synthetic_engineering_only',
            'real_data_in_package':False,'ko_count':9069,'batch_single_max_absolute_difference':difference,
            'models_retrained':False,'new_accuracy_claim':False}
    write_json(output/'selftest_report.json',result);return result
