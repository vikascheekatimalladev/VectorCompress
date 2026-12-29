"""Run with PYTHONPATH=src python3 -m unittest discover -s tests."""
from io import BytesIO
import json
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from storage.lossless import encode, encode_pixels, source_pixels
from storage.vcomp import read_model


class TestLossless(unittest.TestCase):
    def check(self, a):
        stream=BytesIO()
        Image.fromarray(a).save(stream,format="PNG")
        data=encode(stream.getvalue())
        with ZipFile(BytesIO(data)) as z:
            self.assertEqual(set(z.namelist()),{"factors.i16","residual.bin","metadata.json"})
            self.assertEqual(json.loads(z.read("metadata.json"))["version"],4)
        png=read_model(data).decode().png()
        np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(png))),a)
        return data

    def test_modes_and_sizes(self):
        rng=np.random.default_rng(536)
        for shape in ((1,1),(1,9,2),(99,1,3),(83,151,4),(257,257,3),(13,2900),(300,12,2)):
            with self.subTest(shape=shape):
                a=rng.integers(256,size=shape,dtype=np.uint8)
                if len(shape)==3 and shape[-1]==4:
                    a[:5,:,3]=0
                self.check(a)

    def test_constant_and_structured(self):
        self.check(np.zeros((20,30),dtype=np.uint8))
        ramp=np.tile(np.arange(256,dtype=np.uint8),(320,1))
        self.assertLess(len(self.check(ramp)),ramp.nbytes)

    def test_no_silent_depth_loss(self):
        out=BytesIO()
        Image.fromarray(np.arange(40,dtype=np.uint16).reshape(5,8)).save(out,format="PNG")
        with self.assertRaises(ValueError):
            source_pixels(out.getvalue())

    def test_tamper_even_with_valid_zip_crc(self):
        data=encode_pixels(np.full((31,54,3),123,dtype=np.uint8),"RGB")
        with ZipFile(BytesIO(data)) as z:
            parts={key:z.read(key) for key in z.namelist()}
        for name in ("residual.bin","metadata.json"):
            damaged=BytesIO()
            with ZipFile(damaged,"w",compression=ZIP_DEFLATED) as out:
                for key,payload in parts.items():
                    if key==name=="residual.bin":
                        payload=payload[:-1]+bytes([payload[-1]^1])
                    if key==name=="metadata.json":
                        payload=json.dumps(dict(json.loads(payload),width=65535)).encode()
                    out.writestr(key,payload)
            with self.assertRaises(ValueError):
                read_model(damaged.getvalue()).decode()
