import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from engine import _make_result_record, _patched_runner_source, _save_process_strip


class MakeResultRecordTests(unittest.TestCase):
    def test_result_fields_override_duplicate_config_fields(self):
        image = Image.new("RGB", (2, 2), "white")
        result = _make_result_record(
            "lab_example",
            "deblur",
            image,
            12.5,
            23.1,
            None,
            {"task": "from-config", "run": "from-config", "lambda_": 7.0},
        )

        self.assertEqual(result["task"], "deblur")
        self.assertEqual(result["run"], "lab_example")
        self.assertEqual(result["lambda_"], 7.0)
        self.assertEqual(result["psnr"], 23.1)
        self.assertIsNone(result["lpips"])


class ProcessStripTests(unittest.TestCase):
    def test_saves_frames_in_order_as_one_horizontal_strip(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "01.png"
            second = Path(directory) / "02.png"
            destination = Path(directory) / "process.png"
            Image.new("RGB", (2, 2), "red").save(first)
            Image.new("RGB", (2, 2), "blue").save(second)

            result = _save_process_strip([first, second], destination)

            self.assertEqual(result, destination)
            with Image.open(destination) as strip:
                self.assertEqual(strip.size, (4, 2))
                self.assertEqual(strip.getpixel((0, 0)), (255, 0, 0))
                self.assertEqual(strip.getpixel((3, 0)), (0, 0, 255))


class RunnerProcessCaptureTests(unittest.TestCase):
    def test_runner_patch_captures_intermediate_frames(self):
        source = """def main():
    test_results_ave = OrderedDict()
    if config.task == "sr":
        lambdas = [config.lambda_]
        test_rho(config)
    ave_psnr_sf = 0
    def test_rho(config):
        for batch in dataloader:
            # reverse diffusion for one image from random noise
            for i in range(len(seq)):
                pass
                # save the process
                x_0 = (x/2+0.5)

            total_num += batch_size
            img_L = util.single2uint(img_L).squeeze()
"""

        patched = _patched_runner_source(source)

        self.assertIn("lab_process_frames.append", patched)
        self.assertIn("min(12, len(seq))", patched)
        self.assertIn("lab_process_{process_index:02d}_", patched)


if __name__ == "__main__":
    unittest.main()
