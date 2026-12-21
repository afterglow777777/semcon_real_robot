"""Offline RPC test. A lightweight subprocess stands in for SSH and server weights."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from upper.semcon_v22g.remote import RemoteBrain


STUB = """
import json, sys, time, types
from upper.semcon_v22g import remote_worker as worker

class Qwen:
    def __init__(self, path, adapter, **kwargs):
        self.adapter = adapter
        self.m = types.SimpleNamespace(disable_adapter=lambda: None)
        self.placement = kwargs

    def ask(self, system, user, images, *, native, limit):
        if system == 'invalid':
            raise ValueError('bad model JSON')
        if system == 'stalled':
            time.sleep(30)
        return dict(native=native, limit=limit, user=user, placement=self.placement,
                    sizes=[im.size for im in images], pixels=[im.getpixel((2, 1)) for im in images])

sys.modules['bridge'] = types.SimpleNamespace(Qwen=Qwen)
worker.probe = lambda gpus: dict(enough_memory=True)
worker.serve(sys.argv[1], sys.argv[2], lambda **msg: print(json.dumps(msg), flush=True))
"""


class RemoteTest(unittest.TestCase):
    def client(self, gpus):
        brain = RemoteBrain(gpus=gpus)
        spawn = patch.object(brain, "_spawn", side_effect=lambda mode: subprocess.Popen(
            [sys.executable, "-B", "-u", "-c", STUB, gpus, mode],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ))
        spawn.start()
        self.addCleanup(spawn.stop)
        self.addCleanup(brain.close)
        return brain

    def test_switch_adapter_and_preserve_images(self):
        brain = self.client("0,1")
        self.assertTrue(brain.probe()["enough_memory"])
        brain.start().start()
        proc = brain._proc
        image = np.zeros((6, 19, 3), dtype=np.uint8)
        image[1, 2] = [127, 9, 251]
        first = brain.ask("semantic", "红杯", [image], limit=640)
        self.assertFalse(first["native"])
        self.assertEqual(first["user"], "红杯")
        self.assertEqual(first["limit"], 640)
        self.assertEqual(first["placement"]["max_memory"], {"0": "34GiB", "1": "34GiB"})
        with self.assertRaisesRegex(ValueError, "bad model JSON"):
            brain.ask("invalid", "", [image])
        second = brain.ask("ground", "", [image, Image.fromarray(image[:, :8])], native=True)
        self.assertTrue(second["native"])
        self.assertEqual(second["sizes"], [[19, 6], [8, 6]])
        self.assertEqual(second["pixels"], [[127, 9, 251]] * 2)
        self.assertIs(brain._proc, proc)
        brain.close()
        self.assertIsNotNone(proc.poll())
        with self.assertRaises(RuntimeError):
            brain.ask("semantic", "", [])

    def test_timeout_reaps_process(self):
        brain = self.client("2").start()
        self.assertFalse(brain.ask("semantic", "", [])["placement"])
        proc = brain._proc
        brain.timeout_s = 0.1
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            brain.ask("stalled", "", [])
        self.assertIsNotNone(proc.poll())

    def test_invalid_settings_rejected_before_launch(self):
        for gpus in ["0,0", "1 2", "", "1,2,3", "0;command"]:
            with self.assertRaises(ValueError):
                RemoteBrain(gpus=gpus)
        with self.assertRaises(ValueError):
            RemoteBrain(host="-oBadOption")


if __name__ == "__main__":
    unittest.main()
