"""Offline checks for the demo and host. Run with python twin/test_modes.py."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import demo
from twin import CORE_MHZ, DISABLED, ROOT, Twin, mode_thr
import zero7_cnn as host


class RuntimeTests(unittest.TestCase):
    def test_presets_and_spi_bytes(self):
        self.assertEqual(list(host.ADAPTIVE), mode_thr("adaptive"))
        self.assertEqual(mode_thr("selective"), [DISABLED, DISABLED, 76303])
        self.assertEqual(mode_thr("accuracy"), [DISABLED, DISABLED, DISABLED - 1])
        with patch.object(host, "Zero7CNN", autospec=True) as device, \
                patch.object(sys, "argv", ["zero7_cnn.py", "--mode", "accuracy"]), \
                redirect_stdout(io.StringIO()):
            host.main()
            self.assertEqual([c.args for c in device.return_value.set_thr.call_args_list],
                             [])
            device.return_value.set_mode.assert_called_once_with("accuracy")
        acc = host.Zero7CNN.__new__(host.Zero7CNN)
        acc.spi = Mock()
        acc.set_mode("accuracy")
        self.assertEqual([c.args[0] for c in acc.spi.xfer3.call_args_list],
                         [[3, 255, 255, 255, 127], [4, 255, 255, 255, 127], [5, 254, 255, 255, 127],
                          [6, 255, 255, 255, 127]])
        acc.spi.reset_mock()
        acc.set_mode("auto")
        self.assertEqual([c.args[0] for c in acc.spi.xfer3.call_args_list][2:],
                         [[5, 254, 255, 255, 127], [6, 0, 0, 0, 0]])

    def test_benchmark_wraps(self):
        class Device:
            sent = done = 0

            def status(self):
                if self.sent - self.done == 2 or self.sent == 1000:
                    self.done += 1
                return dict(seq=(255 + self.done) % 256, bank_full=0, overflow=0)

            def send(self, image):
                self.sent += 1

        device = Device()
        with redirect_stdout(io.StringIO()):
            host.run_bench(device, 1000)
        self.assertEqual((device.sent, device.done), (1000, 1000))

    def test_camera_mode_switch(self):
        video = Mock()
        video.read.side_effect = [(True, np.zeros((240, 320, 3), np.uint8)) for _ in range(4)]
        tw = Mock()
        tw.classify.side_effect = [
            dict(cls=0, exit=e, cycles=100, z=[[1, 0, 0, 0]]) for e in (1, 3, 4, 2)]
        with patch.object(cv2, "VideoCapture", return_value=video), patch.object(cv2, "imshow"), \
                patch.object(cv2, "waitKey", side_effect=map(ord, "mmmq")), patch.object(cv2, "destroyAllWindows"):
            demo.run_camera(tw, mode_thr("adaptive"), CORE_MHZ, 0, "adaptive")
        self.assertEqual([c.args[1] for c in tw.classify.call_args_list],
                         [mode_thr(m) for m in ("adaptive", "selective", "accuracy", "adaptive")])
        self.assertEqual(demo.exit_label(4), "exit 4 / layer 6 + mirror")
        video.release.assert_called_once()

    def test_paired_comparison(self):
        inputs = [(str(i), None, object(), label) for i, label in enumerate(("cat", "dog", "unknown"))]
        tw = Mock()
        tw.classify.side_effect = [dict(cls=cls, cycles=125000) for cls in (1, 0, 0, 1, 1, 2, 0, 3, 3)]
        output = io.StringIO()
        with patch.object(demo, "image_inputs", return_value=inputs), redirect_stdout(output):
            demo.compare_images(tw, "unused", CORE_MHZ)
        self.assertIn("3 predictions changed", output.getvalue())
        self.assertIn("Adaptive 1/2", output.getvalue())
        self.assertIn("selective 2/2", output.getvalue())
        self.assertIn("accuracy mode 1/2", output.getvalue())
        self.assertIn("1 corrected, 1 regressed", output.getvalue())
        calls = tw.classify.call_args_list
        for i in range(0, len(calls), 3):
            self.assertIs(calls[i].args[0], calls[i+1].args[0])
            self.assertIs(calls[i].args[0], calls[i+2].args[0])

    def test_batch_wrap_and_missed_frame(self):
        acc = host.Zero7CNN.__new__(host.Zero7CNN)
        def statuses(*seqs):
            return [dict(seq=s, busy=0, bank_full=0, overflow=0, magic=0xA5) for s in seqs]
        acc.status = Mock(side_effect=statuses(255, 255, 0, 1))
        acc.send = Mock()
        self.assertEqual([r["seq"] for r in acc.classify_batch([1, 2])], [0, 1])
        self.assertEqual(acc.send.call_count, 2)
        acc.status = Mock(side_effect=statuses(255, 255, 1))
        with self.assertRaisesRegex(RuntimeError, "missed"):
            acc.classify_batch([1, 2])

    def test_stream_folder_keeps_labels_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            for i, label in enumerate(host.CLASSES):
                path = Path(folder) / label
                path.mkdir()
                image = np.full((32, 32, 3), i, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(path / "test.png"), image))
            acc = Mock()
            acc.classify_batch.side_effect = lambda images: [
                dict(cls=int(img[0, 0, 0]), cycles=143685, exit=3) for img in images]
            output = io.StringIO()
            with redirect_stdout(output):
                host.run_images(acc, folder, stream=True)
            acc.classify_batch.assert_called_once()
            self.assertIn("accuracy 4/4", output.getvalue())
            self.assertIn("[0, 0, 4] + 0 mirrored", output.getvalue())

    @unittest.skipUnless((Path(ROOT) / "build/twin/cnn_twin.dll").exists(), "build twin first")
    def test_folder_with_real_rtl(self):
        tw = Twin()
        with tempfile.TemporaryDirectory() as folder:
            image = np.random.default_rng(42).integers(0, 256, (48, 48, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(Path(folder) / "frame.png"), image))
            output = io.StringIO()
            with redirect_stdout(output):
                demo.run_images(tw, folder, mode_thr("accuracy"), CORE_MHZ, False, "accuracy")
                acc = Mock()
                acc.classify.return_value = dict(cls=0, exit=4, latency_ms=3, fpga_ms=2.261)
                host.run_images(acc, folder)
            self.assertIn("282620 cyc", output.getvalue())
            self.assertEqual(output.getvalue().count("[0, 0, 0] + 1 mirrored"), 2)


if __name__ == "__main__":
    unittest.main()
