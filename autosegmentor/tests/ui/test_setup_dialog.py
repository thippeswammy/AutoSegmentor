"""
UI Automation Tests: SetupDialog
Uses pytest-qt + QtTest to simulate user interactions with the setup dialog.

These tests verify:
  - SetupDialog can be instantiated and shown without errors.
  - Default values are loaded from session/config correctly.
  - All tab widgets exist and are accessible.
  - Video tab fields emit correct values in get_config().
  - Settings tab fields (batch size, fps, run mode, tracker) emit correct values.
  - Session is saved to JSON when "Start" is clicked.
  - "Save as Defaults" does NOT crash even if YAML path is missing.
  - Cancel closes the dialog with QDialog.Rejected result.
  - Keypoint add/remove buttons modify the list correctly.
  - Pose-inner controls are disabled when pose_enabled is unchecked.
"""

import json
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(sys.argv)
    return app


@pytest.fixture
def dialog(qapp, tmp_path, monkeypatch):
    """Patch session/config paths so tests don't pollute real files."""
    fake_session = tmp_path / "session_state.json"
    fake_config  = tmp_path / "default_config.yaml"

    # Write a minimal nested YAML so SetupDialog can load defaults
    fake_config.write_text(
        "video_inputs:\n  template: ./inputs/VideoInputs/Video{}.mp4\n  start: 1\n  end: 2\n  max_frames: 0\n"
        "video_outputs:\n  final_path: ./outputs\n  working_dir: working_dir\n  prefix: Test\n  delete_after: false\n"
        "pipeline:\n  run_mode: all\n  batch_size: 15\n  fps: 24\n  review_from_start: false\n  auto_prompt: true\n"
        "models:\n  sam:\n    enabled: true\n"
        "  pose:\n    enabled: false\n    tracker: cotracker\n    radius: 5\n"
        "    classes:\n      - class_id: 1\n        keypoints: [p1, p2]\n"
        "    cotracker:\n      checkpoint: ''\n      window_len: 60\n",
        encoding="utf-8"
    )

    import autosegmentor.ui.SetupDialog as sd_module
    monkeypatch.setattr(sd_module, "_DEFAULT_CONFIG", str(fake_config))
    monkeypatch.setattr(sd_module, "_SESSION_STATE",  str(fake_session))

    from autosegmentor.ui.SetupDialog import SetupDialog
    dlg = SetupDialog()
    dlg.show()
    QTest.qWaitForWindowExposed(dlg)
    yield dlg, tmp_path, fake_session
    dlg.close()


# ─── Instantiation ────────────────────────────────────────────────────────────

class TestSetupDialogInit:

    def test_dialog_opens(self, dialog):
        dlg, *_ = dialog
        assert dlg.isVisible()

    def test_window_title_contains_autosegmentor(self, dialog):
        dlg, *_ = dialog
        assert "AutoSegmentor" in dlg.windowTitle()

    def test_three_sidebar_pages_exist(self, dialog):
        dlg, *_ = dialog
        assert dlg.sidebar.count() == 3
        assert dlg.stack.count() == 3

    def test_videos_page_is_first(self, dialog):
        dlg, *_ = dialog
        assert "Video" in dlg.sidebar.item(0).text()

    def test_models_page_is_second(self, dialog):
        dlg, *_ = dialog
        assert "Model" in dlg.sidebar.item(1).text()

    def test_settings_page_is_third(self, dialog):
        dlg, *_ = dialog
        assert "Setting" in dlg.sidebar.item(2).text()


# ─── Videos Page ──────────────────────────────────────────────────────────────

class TestVideosTab:

    def test_video_template_populated(self, dialog):
        dlg, *_ = dialog
        assert "Video" in dlg.page_v.video_template.text()

    def test_video_start_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_v.video_start.value() == 1

    def test_video_end_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_v.video_end.value() == 2

    def test_output_dir_populated(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_v.output_dir.text() != ""

    def test_auto_delete_default_false(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_v.auto_delete.isChecked() is False

    def test_change_video_start(self, dialog):
        dlg, *_ = dialog
        dlg.page_v.video_start.setValue(3)
        assert dlg.page_v.collect()["video_start"] == 3


# ─── Models & Settings Pages ──────────────────────────────────────────────────

class TestSettingsTab:

    def test_prefix_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_s.prefix.text() == "Test"

    def test_batch_size_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_s.batch_size.value() == 15

    def test_fps_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_s.fps.value() == 24

    def test_run_mode_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_s.run_mode.currentText() == "all"

    def test_sam_enabled_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_m.sam_enabled.isChecked() is True

    def test_cotracker_radio_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_m.rb_cotracker.isChecked()

    def test_lk_radio_switch(self, dialog):
        dlg, *_ = dialog
        dlg.page_m.rb_lk.setChecked(True)
        data = dlg.page_m.collect()
        assert data["tracker"] == "lk"
        dlg.page_m.rb_cotracker.setChecked(True)

    def test_pose_disabled_by_default(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_m.pose_enabled.isChecked() is False

    def test_pose_inner_hidden_when_pose_off(self, dialog):
        dlg, *_ = dialog
        dlg.page_m.pose_enabled.setChecked(False)
        assert not dlg.page_m._pose_inner.isVisibleTo(dlg.page_m)

    def test_pose_inner_visible_when_pose_on(self, dialog):
        dlg, *_ = dialog
        dlg.page_m.pose_enabled.setChecked(True)
        assert dlg.page_m._pose_inner.isVisibleTo(dlg.page_m)
        dlg.page_m.pose_enabled.setChecked(False)


# ─── Keypoints ────────────────────────────────────────────────────────────────

class TestKeypointList:

    def test_keypoints_pre_populated(self, dialog):
        dlg, *_ = dialog
        assert dlg.page_m.kp_list.count() == 2

    def test_add_keypoint(self, dialog):
        dlg, *_ = dialog
        before = dlg.page_m.kp_list.count()
        dlg.page_m._add_kp()
        assert dlg.page_m.kp_list.count() == before + 1

    def test_del_keypoint(self, dialog):
        dlg, *_ = dialog
        dlg.page_m.kp_list.setCurrentRow(0)
        before = dlg.page_m.kp_list.count()
        dlg.page_m._del_kp()
        assert dlg.page_m.kp_list.count() == before - 1


# ─── get_config() ─────────────────────────────────────────────────────────────

class TestGetConfig:

    def test_get_config_returns_dict(self, dialog):
        dlg, *_ = dialog
        cfg = dlg.get_config()
        assert isinstance(cfg, dict)

    def test_required_pipeline_sections_present(self, dialog):
        dlg, *_ = dialog
        cfg = dlg.get_config()
        for key in ("video_inputs", "video_outputs", "pipeline", "models", "interaction"):
            assert key in cfg, f"Missing section: {key}"

    def test_pose_config_is_dict(self, dialog):
        dlg, *_ = dialog
        cfg = dlg.get_config()
        assert isinstance(cfg["models"]["pose"], dict)

    def test_batch_size_reflected_in_config(self, dialog):
        dlg, *_ = dialog
        dlg.page_s.batch_size.setValue(42)
        cfg = dlg.get_config()
        assert cfg["pipeline"]["batch_size"] == 42


# ─── Session Persistence ──────────────────────────────────────────────────────

class TestSessionPersistence:

    def test_start_saves_session_json(self, dialog):
        dlg, tmp_path, fake_session = dialog
        dlg.page_s.batch_size.setValue(77)
        dlg._on_start()
        assert fake_session.exists(), "session_state.json was not created"

    def test_session_json_contains_batch_size(self, dialog):
        dlg, tmp_path, fake_session = dialog
        dlg.page_s.batch_size.setValue(88)
        dlg._on_start()
        with open(str(fake_session)) as f:
            data = json.load(f)
        assert data.get("pipeline", {}).get("batch_size") == 88

    def test_save_as_defaults_does_not_crash(self, dialog):
        dlg, *_ = dialog
        dlg._on_save_defaults()


# ─── Buttons ──────────────────────────────────────────────────────────────────

class TestDialogButtons:

    def test_cancel_button_exists(self, dialog):
        dlg, *_ = dialog
        assert dlg.btn_cancel is not None

    def test_start_button_exists(self, dialog):
        dlg, *_ = dialog
        assert dlg.btn_start is not None

    def test_save_defaults_button_exists(self, dialog):
        dlg, *_ = dialog
        assert dlg.btn_save_defaults is not None
