"""Release-boundary checks: path relocation, caption isolation and sealed scoring."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest

from release_tools.data import restore_split,relocate
from release_tools.inference import load_inputs,verified_receipt

class ReleaseBoundaryTests(unittest.TestCase):
    def test_recipe_restores_exact_text_and_membership_without_changing_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);recipe=root/'recipe';raw=root/'raw';recipe.mkdir();raw.mkdir()
            annotation={'video':{'sentences':['local source text']}}
            (raw/'UCFCrime_Train.json').write_text(json.dumps(annotation))
            text='local source text'
            row={'sample_id':'stable-id','video_id':'video','caption_index':0,'split':'train',
                 'content_group':'fixed-group','video_path':'@DATA_ROOT@/UCF-Crime/video.mp4',
                 'caption_sha256':hashlib.sha256(text.encode()).hexdigest()}
            (recipe/'captions.jsonl').write_text(json.dumps(row)+'\n')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            raw_sha=digest(raw/'UCFCrime_Train.json')
            manifest={'schema':'jvc_split_recipe_v1','files':{'captions.jsonl':{'recipe_sha256':digest(recipe/'captions.jsonl')}},
                      'uca_json_sha256':{'UCFCrime_Train.json':raw_sha},'original_package_registry_sha256':'original'}
            (recipe/'recipe_manifest.json').write_text(json.dumps(manifest))
            report=restore_split(root/'media',raw,root/'output',recipe,validate=False)
            result=json.loads((root/'output/captions.jsonl').read_text())
            self.assertEqual(result['caption'],text)
            self.assertEqual((result['sample_id'],result['content_group'],result['split']),('stable-id','fixed-group','train'))
            self.assertEqual(result['video_path'],str(root/'media/UCF-Crime/video.mp4'))
            self.assertNotIn('caption',json.loads((recipe/'captions.jsonl').read_text()))
            self.assertEqual(digest(raw/'UCFCrime_Train.json'),raw_sha)
            self.assertEqual(report['restored_training_validation_captions'],1)
            with self.assertRaises(FileExistsError):restore_split(root/'media',raw,root/'output',recipe,validate=False)

    def test_relocation_refuses_parent_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):relocate('@DATA_ROOT@/../escape',Path(folder))

    def test_prediction_input_rejects_labels_and_path_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);media=root/'video.mp4';media.write_bytes(b'fixture')
            row={'sample_id':'case','video_path':str(media),'video_bytes':7,'decoded_frames':1,'fps':1.,'duration_seconds':1.}
            manifest=root/'inputs.jsonl';manifest.write_text(json.dumps({**row,'caption':'reference'})+'\n')
            with self.assertRaises(ValueError):load_inputs(manifest)
            manifest.write_text(json.dumps({**row,'sample_id':'../escape'})+'\n')
            with self.assertRaises(ValueError):load_inputs(manifest)

    def test_scoring_receipt_refuses_partial_or_changed_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);payload=root/'case.npz';payload.write_bytes(b'original')
            receipt={'schema':'jvc_predictions_v1','complete':True,'reference_labels_or_captions_read':False,
                'limit_requested':1,'parents':[{'prediction_file':payload.name,'sha256':hashlib.sha256(payload.read_bytes()).hexdigest()}]}
            record=root/'COMPLETED.json';record.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):verified_receipt(root)
            receipt['limit_requested']=None;record.write_text(json.dumps(receipt));payload.write_bytes(b'changed')
            with self.assertRaises(ValueError):verified_receipt(root)

if __name__=='__main__':unittest.main()
