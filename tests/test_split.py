"""连续片段、时间隔离和比例上限回归检查。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from split import make_plan, split_video


def fixture(video='3/a.avi', count=400):
    return [dict(image=f'3/a__f{i*7:06d}.png', cls='3', video=video,
                 frame=i*7, fps=165.34) for i in range(count)]


class TemporalSplitTests(unittest.TestCase):
    def test_contiguous_validation_time_gap_and_cap(self):
        rows = fixture()
        plan = split_video(rows, .85, 0)
        self.assertEqual(plan, split_video(rows, .85, 0))
        frames = {s: [r['frame'] for r in plan if r['split'] == s]
                  for s in ('train', 'val', 'excluded')}
        self.assertEqual(len(frames['val']), 60)
        self.assertTrue(frames['train'])
        self.assertTrue(frames['excluded'])
        self.assertLessEqual(len(frames['val']) / (len(frames['train']) + len(frames['val'])), .2)
        self.assertTrue(all(b-a == 7 for a,b in zip(frames['val'], frames['val'][1:])))
        self.assertGreater(min(abs(a-b) / 165.34 for a in frames['train'] for b in frames['val']), .5)
        self.assertEqual(len(plan), len(rows))

    def test_short_video_cannot_satisfy_constraints(self):
        with self.assertRaises(ValueError):
            split_video(fixture(count=4), .85, 0)

    def test_missing_fps_rejected(self):
        rows=fixture()
        del rows[0]['fps']
        with self.assertRaises(KeyError):
            split_video(rows, .85, 0)

    def test_manifest_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'3').mkdir()
            rows=fixture()
            for row in rows:
                (root/row['image']).write_bytes(b'fixture')
            (root/'manifest.json').write_text(json.dumps(rows))
            plan=make_plan(root,['3'],.85,0)
            self.assertEqual({r['image'] for r in plan}, {r['image'] for r in rows})
            (root/'3/untracked.png').write_bytes(b'fixture')
            with self.assertRaises(ValueError):
                make_plan(root,['3'],.85,0)


if __name__ == '__main__':
    unittest.main()
