"""RiboFunc research-trial command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from . import __version__


def main() -> None:
    parser=argparse.ArgumentParser(prog='ribofunc-v0',description='Research-trial 16S to KO scores; CPU FP32, frozen SH2 only.')
    parser.add_argument('--version',action='version',version='RiboFunc SH2 v0 '+__version__)
    sub=parser.add_subparsers(dest='command',required=True)
    installed_model=Path(sys.prefix)/'share'/'ribofunc-v0'/'model_bundle'
    default_model=installed_model if installed_model.is_dir() else None
    for name in ['info','verify','predict','self-test']:
        child=sub.add_parser(name)
        child.add_argument('--model',type=Path,default=default_model,required=default_model is None,
                           help='Model bundle directory (defaults to the Conda-installed bundle if present)')
        if name in ['predict','self-test']:
            child.add_argument('--output-dir',type=Path,required=True);child.add_argument('--threads',type=int,default=2)
        if name=='predict':
            child.add_argument('--fasta',type=Path,required=True);child.add_argument('--assembly-map',type=Path)
            child.add_argument('--batch-size',type=int,default=4)
            child.add_argument('--top-k',type=int,default=50,help='TSV rows per item; 0=all. NPZ always includes all KOs.')
    args=parser.parse_args()
    progress=lambda message:print(message,file=sys.stderr,flush=True)
    try:
        from .bundle import ModelBundle
        progress('Checking local model-bundle metadata...');bundle=ModelBundle(args.model)
        if args.command=='info':
            result={k:bundle.meta[k] for k in ['model_id','version','engine','qc','provenance','limitations']}
            result['ko_count']=len(bundle.meta['ko_ids'])
        elif args.command=='verify':result=bundle.verify(progress)
        elif args.command=='self-test':
            from .selftest import selftest
            result=selftest(bundle,args.output_dir,threads=args.threads,progress=progress)
        else:
            from .predict import predict
            result=predict(bundle,args.fasta,args.output_dir,mapping_path=args.assembly_map,threads=args.threads,
                           batch_size=args.batch_size,top_k=args.top_k,progress=progress)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if result.get('status')=='no_sequences_passed_qc':raise SystemExit(2)
    except (ValueError,OSError,KeyError,ImportError) as error:
        print(f'ribofunc-v0: {error}',file=sys.stderr);raise SystemExit(2)


if __name__=='__main__':main()
