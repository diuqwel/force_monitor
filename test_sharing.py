from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
from sharing import ClipboardUnavailable,copy_image,figure_png,save_share_image
from test_viewer_interaction import make_viewer


class SharingTests(unittest.TestCase):
    def test_all_phase_graphs_selectable_with_single_panel_and_one_csv(self):
        viewer=make_viewer()
        for key in ("selected_drag_phase","selected_lift_phase","normal_drag","selected_cd_phase","selected_cdcl_phase"):
            self.assertTrue(viewer.graphs[key].curves,key)
            viewer.choices[0].set(viewer.graphs[key].label)
            viewer.render()
            self.assertEqual(len(viewer.axes),1)
            self.assertEqual(viewer.keys,[key])
        self.assertFalse(viewer.graphs["corrected_drag"].curves)

    def test_shared_image_is_png_with_current_limits_and_metadata(self):
        viewer=make_viewer()
        viewer.window(0)
        with tempfile.TemporaryDirectory() as temp:
            path=save_share_image(viewer.figure,Path(temp)/"shared",viewer.view_metadata())
            with Image.open(path) as image:
                self.assertEqual(image.format,"PNG")
                self.assertGreater(image.width,500)
            metadata=json.loads(path.with_suffix(".view.json").read_text())
            self.assertEqual(metadata["limits"][0]["x"],[0.,4.])
            self.assertEqual(metadata["graphs"],["drag_time"])
            self.assertTrue(figure_png(viewer.figure).startswith(b"\x89PNG\r\n\x1a\n"))

    def test_x11_copy_uses_image_target_and_binary_png(self):
        with patch("sharing.sys.platform","linux"),patch.dict(os.environ,{"WAYLAND_DISPLAY":""}),\
             patch("sharing.shutil.which",return_value="/usr/bin/xclip"),patch("sharing.subprocess.run") as run:
            self.assertEqual(copy_image(b"png-image-bytes",None),"X11")
            self.assertIn("image/png",run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["input"],b"png-image-bytes")

    def test_missing_clipboard_backend_reports_unavailable(self):
        with patch("sharing.sys.platform","linux"),patch("sharing.shutil.which",return_value=None):
            with self.assertRaises(ClipboardUnavailable):copy_image(b"png",None)


if __name__=="__main__":unittest.main()
