import unittest
from unittest.mock import Mock

from PIL import Image, ImageChops

from desktop_app import DiffPIRDesktopApp, _render_demo_preview
from engine import ROOT, prepare_image


class ClearResultPreviewsTests(unittest.TestCase):
    def test_clears_previous_outputs_but_preserves_reference(self):
        app = DiffPIRDesktopApp.__new__(DiffPIRDesktopApp)
        app.image_labels = {
            name: Mock() for name in ("reference", "degraded", "restored")
        }
        app.preview_refs = {
            name: object() for name in ("reference", "degraded", "restored")
        }
        app.image_sources = {
            name: Image.new("RGB", (4, 4)) for name in ("reference", "degraded", "restored")
        }

        app._clear_result_previews()

        app.image_labels["degraded"].configure.assert_called_once_with(
            image="", text="En attente du résultat"
        )
        app.image_labels["restored"].configure.assert_called_once_with(
            image="", text="En attente du résultat"
        )
        self.assertIn("reference", app.preview_refs)
        self.assertNotIn("degraded", app.preview_refs)
        self.assertNotIn("restored", app.preview_refs)
        self.assertIn("reference", app.image_sources)
        self.assertNotIn("degraded", app.image_sources)
        self.assertNotIn("restored", app.image_sources)


class ParameterLoadingTests(unittest.TestCase):
    def test_run_parameters_keep_task_yaml_defaults_without_an_editor(self):
        app = DiffPIRDesktopApp.__new__(DiffPIRDesktopApp)
        app.task_config = {
            "task": "deblur",
            "eta": 0.0,
            "blur_mode": "Gaussian",
            "calc_LPIPS": False,
        }
        app._task_id = Mock(return_value="deblur")
        for name, value in (
            ("lambda_var", "7.0"),
            ("zeta_var", "0.3"),
            ("steps_var", "100"),
            ("noise_var", "12.75"),
            ("seed_var", "42"),
            ("mask_prob_var", "0.5"),
            ("model_var", "diffusion_ffhq_10m"),
        ):
            setattr(app, name, Mock(get=Mock(return_value=value)))
        app.lpips_var = Mock(get=Mock(return_value=True))

        config = app._read_params()

        self.assertEqual(config["blur_mode"], "Gaussian")
        self.assertEqual(config["eta"], 0.0)
        self.assertEqual(config["lambda_"], 7.0)
        self.assertTrue(config["calc_LPIPS"])


class InteractiveDemoTests(unittest.TestCase):
    def test_requested_demo_image_is_available_and_prepared(self):
        image_path = ROOT / "assets" / "demo-default.jpg"

        with Image.open(image_path) as image:
            prepared = prepare_image(image)

        self.assertEqual(prepared.size, (256, 256))

    def test_preview_updates_with_parameters(self):
        source = Image.new("RGB", (256, 256), "white")
        for y in range(256):
            for x in range(128):
                source.putpixel((x, y), (0, 0, 0))

        observation_a, restored_a = _render_demo_preview(source, 2.0, 0.1, 100)
        observation_b, restored_b = _render_demo_preview(source, 20.0, 0.8, 200)

        self.assertEqual(observation_a.size, (256, 256))
        self.assertIsNotNone(ImageChops.difference(observation_a, observation_b).getbbox())
        self.assertIsNotNone(ImageChops.difference(restored_a, restored_b).getbbox())

    def test_preview_updates_only_three_main_images(self):
        app = DiffPIRDesktopApp.__new__(DiffPIRDesktopApp)
        app.demo_image = Image.new("RGB", (256, 256), "white")
        app.demo_lambda_var = Mock()
        app.demo_lambda_var.get.return_value = 2.0
        app.demo_zeta_var = Mock()
        app.demo_zeta_var.get.return_value = 0.1
        app.demo_steps_var = Mock()
        app.demo_steps_var.get.return_value = 100
        app.demo_display_images = {}
        app._fit_demo_image = Mock()

        app._update_demo_preview()

        self.assertEqual(
            [call.args[0] for call in app._fit_demo_image.call_args_list],
            ["reference", "observation", "restored"],
        )
        self.assertEqual(set(app.demo_display_images), {"reference", "observation", "restored"})


if __name__ == "__main__":
    unittest.main()
