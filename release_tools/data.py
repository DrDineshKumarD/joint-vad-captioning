"""Rehydrate the published membership recipe with locally acquired UCA text."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .paths import PROJECT
MARKER='@DATA_ROOT@/'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def inside(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Path escapes its declared root.')
    return path

def relocate(value,data_root):
    if isinstance(value,dict):return {k:relocate(v,data_root) for k,v in value.items()}
    if isinstance(value,list):return [relocate(v,data_root) for v in value]
    if isinstance(value,str) and value.startswith(MARKER):
        return str(inside(data_root,value[len(MARKER):]))
    return value

def restore_split(data_root,uca_json_root,output,recipe=None,validate=True):
    """Preserve IDs/groups/supervision; refuse changed raw annotations or captions."""
    data_root=Path(data_root).expanduser().resolve()
    uca_json_root=Path(uca_json_root).expanduser().resolve()
    output=Path(output).expanduser().resolve()
    recipe=Path(recipe or PROJECT/'data_specs/ucf_aligned_v1').resolve()
    manifest=json.loads((recipe/'recipe_manifest.json').read_text())
    if manifest.get('schema')!='jvc_split_recipe_v1':raise ValueError('Unsupported split recipe.')
    annotations={}
    for name,expected in manifest['uca_json_sha256'].items():
        source=inside(uca_json_root,name)
        if digest(source)!=expected:raise ValueError('UCA source version differs: '+name)
        for key,value in json.loads(source.read_text()).items():
            if key in annotations:raise ValueError('UCA video repeated across original splits: '+key)
            annotations[key]=value
    if output.exists():raise FileExistsError('Choose a new output directory; existing split packages are never overwritten.')
    output.mkdir(parents=True)
    restored_captions=0
    for relative,identity in manifest['files'].items():
        source=inside(recipe,relative)
        if digest(source)!=identity['recipe_sha256']:raise ValueError('Recipe file changed: '+relative)
        destination=inside(output,relative);destination.parent.mkdir(parents=True,exist_ok=True)
        if source.suffix=='.jsonl':
            with source.open() as inp,destination.open('x') as out:
                for line in inp:
                    row=relocate(json.loads(line),data_root)
                    if 'caption_sha256' in row:
                        text=annotations[row['video_id']]['sentences'][row['caption_index']]
                        if hashlib.sha256(text.encode('utf-8')).hexdigest()!=row.pop('caption_sha256'):
                            raise ValueError('UCA caption identity changed: '+row['annotation_id'])
                        row['caption']=text;restored_captions+=1
                    out.write(json.dumps(row,ensure_ascii=False)+'\n')
        else:
            destination.write_text(json.dumps(relocate(json.loads(source.read_text()),data_root),indent=2)+'\n')
    report={'schema':'jvc_restored_split_v1','recipe_manifest_sha256':digest(recipe/'recipe_manifest.json'),
            'original_registry_sha256':manifest['original_package_registry_sha256'],
            'restored_training_validation_captions':restored_captions,
            'membership_policy_changed':False,'new_split_registry_required_after_path_relocation':True,
            'raw_videos_or_source_annotations_modified':False}
    (output/'restoration_report.json').write_text(json.dumps(report,indent=2)+'\n')
    hashes={str(f.relative_to(output)):digest(f) for f in sorted(output.rglob('*')) if f.is_file()}
    (output/'package_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    if validate:
        from vad.data import DatasetBundle
        bundle=DatasetBundle({'dataset':{'split_root':str(output),'test_references_allowed_in_training':False,
            'caption_intervals_are_anomaly_labels':False,
            'expected_detection_counts':{'train':1272,'validation':318,'test':290}}})
        report['validation']=bundle.integrity
    return report
