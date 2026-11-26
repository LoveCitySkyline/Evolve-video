"""Verify actual normalized source pixels, not just a lineage filename match."""
from pathlib import Path
import subprocess

from test_h3_media import H3MediaTests, run_media
from evovideo_skill.h3_media import H3AVConcatTool


class LosslessConcatTests(H3MediaTests):
    def test_changed_tail_keeps_every_prefix_pixel_and_sample_identical(self):
        self.require_processor()
        prefix = self.output/'detailed-prefix.mp4'
        run_media(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                   'testsrc2=s=80x60:r=24:d=1', '-c:v', 'libx264', '-crf', '0', str(prefix)])
        parents = {'prefix': self.artifact(prefix), 'red': self.artifact(self.red),
                   'blue': self.artifact(self.blue)}
        outputs = [self.execute(H3AVConcatTool, {'source_nodes': ['prefix', tail]}, parents)
                   for tail in ('red', 'blue')]
        def pixels(path):
            return subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path),
                '-vf', 'trim=end=1,setpts=PTS-STARTPTS', '-an', '-pix_fmt', 'yuv420p',
                '-f', 'rawvideo', '-'], check=True, capture_output=True).stdout
        expected = pixels(prefix)
        for result in outputs:
            self.assertEqual(pixels(result.metadata['local_video_path']), expected)
            self.assertTrue(result.metadata['concat_encoding']['lossless_after_normalization'])
        # No new source clip, no quality selection, and no generation/model API.
        self.assertNotEqual(Path(outputs[0].metadata['local_video_path']).read_bytes(),
                            Path(outputs[1].metadata['local_video_path']).read_bytes())
