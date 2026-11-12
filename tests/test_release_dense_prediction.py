"""End-to-end temporary-video replay and receipt checks without trained weights."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import av
import numpy as np
import torch
from release_tools.inference import predict,verified_receipt

class FixedScoreModel:
    def encode(self,video):return {'video':video}
    def detection(self,encoded,video):
        if torch.is_grad_enabled():raise AssertionError('Prediction must disable gradients.')
        return {'fused_logits':torch.zeros(len(video))}

class DenseReleaseIntegrationTests(unittest.TestCase):
    def test_complete_two_pass_native_prediction_preserves_all_frames_and_seals_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);video=root/'fixture.mp4'
            with av.open(str(video),'w') as output:
                stream=output.add_stream('mpeg4',rate=8)
                stream.width=32;stream.height=32;stream.pix_fmt='yuv420p'
                for i in range(24):
                    array=np.full((32,32,3),i*6,dtype=np.uint8)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(array,format='rgb24')):output.mux(packet)
                for packet in stream.encode():output.mux(packet)
            inputs=root/'inputs.jsonl'
            inputs.write_text(json.dumps({'sample_id':'synthetic-case','video_path':str(video),
                'video_bytes':video.stat().st_size,'decoded_frames':24,'fps':8.,'duration_seconds':3.})+'\n')
            checkpoint=root/'fixture.pt';checkpoint.write_bytes(b'test loader is mocked')
            config={'seed':43,'model':{'fusion_mask':{'semantic':True,'reconstruction':True}}}
            payload={'config':config,'epoch_completed':10,'global_step':1590}
            with patch('release_tools.inference.load_model',return_value=(FixedScoreModel(),payload,torch.device('cpu'),None)):
                result=predict(checkpoint,inputs,root/'predictions',device='cpu',mode='dense')
            self.assertTrue(result['complete'])
            receipt=verified_receipt(root/'predictions')
            self.assertFalse(receipt['reference_labels_or_captions_read'])
            record=receipt['parents'][0]
            self.assertEqual(record['frame_count'],24)
            with np.load(root/'predictions'/record['prediction_file'],allow_pickle=False) as data:
                self.assertEqual(data['native_frame_scores'].dtype,np.float64)
                np.testing.assert_array_equal(data['native_frame_scores'],np.full(24,.5))
                self.assertTrue(np.all(data['native_votes']>0))

if __name__=='__main__':unittest.main()
