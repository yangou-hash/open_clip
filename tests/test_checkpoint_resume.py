import os
import tempfile
import unittest
from unittest.mock import patch

from open_clip_train.main import get_latest_epoch_checkpoint


class LatestEpochCheckpointTests(unittest.TestCase):
    def test_local_latest_epoch_checkpoint_ignores_non_numbered_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["epoch_1.pt", "epoch_10.pt", "epoch_latest.pt", "notes.pt"]:
                open(os.path.join(tmp, name), "wb").close()

            latest = get_latest_epoch_checkpoint(tmp, remote=False)

        self.assertEqual(os.path.basename(latest), "epoch_10.pt")

    @patch("open_clip_train.main.subprocess.run")
    def test_remote_latest_epoch_checkpoint_uses_numbered_epochs_only(self, run):
        run.return_value.returncode = 0
        run.return_value.stdout = b"2026-01-01 00:00:00 1 epoch_2.pt\n2026-01-01 00:00:00 1 epoch_latest.pt\n2026-01-01 00:00:00 1 epoch_11.pt\n"

        latest = get_latest_epoch_checkpoint("s3://bucket/run/checkpoints", remote=True)

        self.assertEqual(latest, "s3://bucket/run/checkpoints/epoch_11.pt")


if __name__ == "__main__":
    unittest.main()
