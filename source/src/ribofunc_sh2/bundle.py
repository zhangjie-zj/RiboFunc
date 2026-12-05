"""Sealed local model bundle; no network access, training cache or absolute paths."""
from __future__ import annotations

import hashlib
from pathlib import Path
from .io import read_json,require,sha256

NN_FILES=['models/model.py','operators/attention.py','operators/convolution.py','operators/hyena.py']


class ModelBundle:
    def __init__(self,root: Path) -> None:
        self.root=root.resolve();self.meta=read_json(self.root/'manifest.json')
        require(sha256(self.root/'manifest.json')==read_json(self.root/'seal.json')['manifest_sha256'],'Model manifest changed')
        m=self.meta
        require(m['format']=='ribofunc-sh2-model-v0' and m['version']=='0.0.0' and m['engine']=='SH2','Unsupported bundle or ensemble rule')
        require(len(m['ko_ids'])==9069 and len(set(m['ko_ids']))==9069,'Incomplete/reordered KO list')
        require('lightgbm' not in m and 'alpha' not in m,'SH2 package must not contain an ensemble rule')
        for name,expected in m['nn_source_sha256'].items():
            path=Path(__file__).parent/'nn'/name
            require(name in NN_FILES and sha256(path)==expected,'Installed encoder differs from frozen model implementation')
        require(set(m['nn_source_sha256'])==set(NN_FILES),'Incomplete encoder source provenance')
        expected=set(m['files'])|{'manifest.json','seal.json'}
        actual={p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file()}
        require(actual==expected,'Model bundle has missing or unexpected files')
        for name in m['files']:self.path(name)

    def path(self,name: str) -> Path:
        require(name in self.meta['files'],'Unlisted model file')
        path=self.root/name
        require(not path.is_symlink() and path.resolve().is_relative_to(self.root) and path.is_file(),'Model file path escapes bundle')
        return path

    def read_checked(self,name: str) -> bytes:
        value=self.path(name).read_bytes()
        require(hashlib.sha256(value).hexdigest()==self.meta['files'][name]['sha256'],f'Model file changed: {name}')
        return value

    def verify(self,progress=None) -> dict:
        total=len(self.meta['files'])
        for i,(name,meta) in enumerate(self.meta['files'].items(),1):
            p=self.path(name)
            require(p.stat().st_size==meta['bytes'] and sha256(p)==meta['sha256'],f'Model file changed: {name}')
            if progress and (i%256==0 or i==total):progress(f'verified files={i}/{total}')
        return {'status':'model_bundle_verified','ko_count':len(self.meta['ko_ids']),'files_verified':total,
                'manifest_sha256':sha256(self.root/'manifest.json'),'engine':'SH2'}
