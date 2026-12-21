"""Run from the project root against a running server using unittest discover."""
import json
import os
from pathlib import Path
import unittest
import uuid
from urllib import request, error

from scripts.common import PROMPT
from scripts.infer_service import SAFETY_NOTICE

SAMPLES = Path(__file__).resolve().parents[1] / "static" / "samples"
BASE = "http://127.0.0.1:" + os.getenv("PANTRY_PORT", "7860")
EXPECTED = {
    "freshapples_5": "apple_fresh",
    "freshbanana_3": "banana_fresh",
    "freshoranges_1": "orange_fresh",
    "rottenapples_5": "apple_rotten",
    "rottenbanana_5": "banana_rotten",
    "rottenoranges_7": "orange_rotten",
}


def predict(data, prompt=PROMPT):
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n'
            f'{prompt}\r\n--{boundary}\r\n'
            'Content-Disposition: form-data; name="image"; filename="input.jpg"\r\n'
            'Content-Type: image/jpeg\r\n\r\n').encode()
    body += data + f'\r\n--{boundary}--\r\n'.encode()
    req = request.Request(BASE + '/api/predict', data=body, headers={
        'Content-Type': f'multipart/form-data; boundary={boundary}'})
    with request.urlopen(req, timeout=120) as res:
        return json.load(res)


class WebTests(unittest.TestCase):
    def test_page_and_config(self):
        with request.urlopen(BASE + "/") as res:
            self.assertIn("水果外观检测", res.read().decode())
        with request.urlopen(BASE + "/api/config") as res:
            cfg = json.load(res)
            self.assertEqual(cfg["prompt"], PROMPT)
            self.assertEqual(cfg["notice"], SAFETY_NOTICE)

    def test_reject_prompt_change(self):
        with self.assertRaises(error.HTTPError) as ctx:
            predict(b"invalid", PROMPT + " ")
        self.assertEqual(ctx.exception.code, 400)

    def test_reject_invalid_upload(self):
        with self.assertRaises(error.HTTPError) as ctx:
            predict(b"invalid")
        self.assertEqual(ctx.exception.code, 422)

    def test_real_inference(self):
        for name, label in EXPECTED.items():
            with self.subTest(image=name):
                result = predict((SAMPLES / (name + ".jpg")).read_bytes(),
                                 PROMPT.replace("\n", "\r\n"))
                self.assertFalse(result["mock"])
                self.assertTrue(result["is_valid"])
                self.assertEqual(result["label"], label)
                self.assertEqual(result["fruit"] + "_" + result["state"], label)
                self.assertTrue(0 <= result["confidence"] <= 1)
                self.assertEqual(result["notice"], SAFETY_NOTICE)


if __name__ == "__main__":
    unittest.main()
