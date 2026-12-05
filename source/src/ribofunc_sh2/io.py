"""FASTA QC and explicit exact-unique assembly mapping, independent of training data."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:raise ValueError(message)


def sha256(path: Path) -> str:
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path,value) -> None:
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def tsv(path: Path,fields: list[str],rows) -> None:
    with path.open('x',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t');writer.writeheader();writer.writerows(rows)


def fasta(path: Path) -> list[tuple[str,str]]:
    records=[];sid=None;parts=[];seen=set()
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            line=line.strip()
            if not line:continue
            if line.startswith('>'):
                if sid is not None:records.append((sid,''.join(parts).upper()))
                tokens=line[1:].split();require(bool(tokens),'Empty FASTA header')
                sid=tokens[0];require(sid not in seen,f'Duplicate FASTA ID: {sid}');seen.add(sid);parts=[]
            else:
                require(sid is not None,'Sequence occurs before a FASTA header');parts.append(line)
    if sid is not None:records.append((sid,''.join(parts).upper()))
    require(bool(records),'No FASTA records')
    return records


def qc_records(records: list[tuple[str,str]],qc: dict) -> tuple[list[dict],list[dict]]:
    accepted=[];rejected=[];iupac=set('ACGTNRYSWKMBDHV')
    for sid,sequence in records:
        n=len(sequence);fraction=sum(sequence.count(b) for b in 'ACGT')/n if n else 0.
        reason=None
        if not set(sequence)<=iupac:reason='non_DNA_IUPAC_characters'
        elif not qc['min_length']<=n<=qc['max_length']:reason='outside_training_length_range'
        elif fraction<qc['min_acgt']:reason='below_training_ACGT_fraction'
        row={'sequence_id':sid,'length':n,'acgt_fraction':fraction}
        if reason:rejected.append({**row,'reason':reason})
        else:
            normalized=''.join(b if b in 'ACGT' else 'N' for b in sequence)
            accepted.append({**row,'sequence':normalized,'ambiguities_as_N':sum(b not in 'ACGT' for b in sequence)})
    return accepted,rejected


def assembly_mapping(path: Path,all_ids: list[str]) -> dict[str,str]:
    with path.open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle,delimiter='\t')
        require(reader.fieldnames is not None and {'sequence_id','assembly_id'}<=set(reader.fieldnames),
                'Assembly map needs sequence_id and assembly_id columns')
        result={}
        for row in reader:
            sid,assembly=row['sequence_id'],row['assembly_id']
            require(bool(sid) and bool(assembly) and sid not in result,'Empty or duplicate assembly-map ID')
            result[sid]=assembly
    require(set(result)==set(all_ids),'Assembly map must cover every FASTA ID exactly; no unknown IDs')
    return result


def unique_groups(accepted: list[dict],mapping: dict[str,str]) -> tuple[list[str],list[list[int]],list[dict]]:
    grouped={}
    for i,row in enumerate(accepted):grouped.setdefault(mapping[row['sequence_id']],[]).append(i)
    assemblies=sorted(grouped);groups=[];details=[]
    for assembly in assemblies:
        selected=[];seen=set()
        for i in grouped[assembly]:
            sequence=accepted[i]['sequence']
            if sequence not in seen:selected.append(i);seen.add(sequence)
        groups.append(selected);details.append({'assembly_id':assembly,'accepted_records':len(grouped[assembly]),
                                                'unique_sequences':len(selected),'duplicate_records_ignored':len(grouped[assembly])-len(selected)})
    return assemblies,groups,details
