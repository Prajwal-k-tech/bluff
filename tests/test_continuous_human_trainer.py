"""Unit tests for the Continuous Human Telemetry Ingestion & Distillation Pipeline."""

import os
import json
import pytest
import torch

from nn.model import BluffNet
from nn.training import save_checkpoint
from scripts import continuous_human_trainer as trainer


class TestContinuousHumanTrainer:
    @pytest.fixture(autouse=True)
    def isolate_training_state(self, monkeypatch, tmp_path):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setattr(trainer, "BUFFER_FILE", str(tmp_path / "buffer.pt"))
        monkeypatch.setattr(trainer, "MANIFEST_FILE", str(tmp_path / "manifest.json"))

    def test_buffer_save_and_load(self, tmp_path):
        test_states = torch.randn(10, 39)
        test_actions = torch.randint(0, 54, (10,))
        test_masks = torch.ones(10, 54, dtype=torch.bool)

        # Use temporary file location
        test_buf = str(tmp_path / "test_buf.pt")
        torch.save({"states": test_states, "actions": test_actions, "masks": test_masks}, test_buf)

        loaded = torch.load(test_buf, weights_only=True)
        assert loaded["states"].shape == (10, 39)
        assert loaded["actions"].shape == (10,)
        assert loaded["masks"].shape == (10, 54)

    def test_append_to_buffer_growth(self):
        new_states = torch.randn(15, 39)
        new_actions = torch.randint(0, 54, (15,))
        new_masks = torch.ones(15, 54, dtype=torch.bool)

        initial_count = 0
        old_s, _, _ = trainer.load_replay_buffer()
        if old_s is not None:
            initial_count = old_s.size(0)

        total_after = trainer.append_to_buffer(new_states, new_actions, new_masks)
        assert total_after == initial_count + 15

    def test_end_to_end_continuous_adaptation(self, tmp_path):
        """Verify full continuous update cycle executes and updates manifest."""
        base = str(tmp_path / "base.pt")
        output = str(tmp_path / "adapted.pt")
        save_checkpoint(BluffNet(), base)
        res = trainer.run_continuous_update(
            base_checkpoint=base,
            output_checkpoint=output,
            epochs=1,
            batch_size=32,
            min_new_samples=64,
        )

        assert "samples_ingested" in res
        assert res["samples_ingested"] >= 64
        assert "final_val_loss" in res
        assert os.path.exists(output)
        assert os.path.exists(trainer.MANIFEST_FILE)

        with open(trainer.MANIFEST_FILE, "r") as f:
            manifest = json.load(f)
            assert len(manifest) >= 1
            latest = manifest[-1]
            assert "timestamp" in latest
            assert latest["checkpoint_promoted"] == output
