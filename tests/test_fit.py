"""The saved printing clearances."""

from __future__ import annotations

import errno
from pathlib import Path

import pytest

from easyholdstrap.errors import Refused
from easyholdstrap.fit import Fit, home, load_fit, save_fit


def test_fit_is_kept():
    save_fit(Fit(thread_mm=0.4))
    assert load_fit() == Fit(thread_mm=0.4)


def test_fit_is_saved_in_the_home_folder(easyholdstrap_home):
    assert save_fit(Fit()) == easyholdstrap_home / "fit.toml"


def test_home_without_the_variable_is_under_config(monkeypatch, tmp_path):
    monkeypatch.delenv("EASYHOLDSTRAP_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert home() == tmp_path / ".config" / "easyholdstrap"


def test_no_file_gives_the_defaults():
    assert load_fit() == Fit()


@pytest.mark.parametrize("text", ["", " \n", "thread_mm = 0.4\n", "thread_mm = 0.4\nteeth_mm = 0.15\nkey_mm = 0.6\nha",
                                  "thread_mm = 0.4\nteeth_mm = 0.15\nkey_mm = 0.6\nhandle_mm = 0."])
def test_a_file_that_was_cut_off_is_refused_and_not_taken_for_the_defaults(easyholdstrap_home, text):
    """Else the next parts would silently be made with other clearances than the ones that were tried."""
    (easyholdstrap_home / "fit.toml").write_text(text)
    with pytest.raises(Refused, match="fit.toml .*easyholdstrap fit"):
        load_fit()


def test_a_full_disk_leaves_the_saved_clearances_as_they_were(easyholdstrap_home, monkeypatch):
    save_fit(Fit(thread_mm=0.4, key_mm=0.6))

    def full(path, *_, **__):
        path.open("w").close()                              # what stood there is gone when the disk is found full
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_text", full)
    monkeypatch.setattr(Path, "write_bytes", full)
    with pytest.raises(Refused, match="No space left on device"):
        save_fit(Fit(thread_mm=0.5))
    assert load_fit() == Fit(thread_mm=0.4, key_mm=0.6)
    assert [path.name for path in easyholdstrap_home.iterdir()] == ["fit.toml"]


@pytest.mark.parametrize("text", ["thread_mm = 'x'", "thread_mm =", "thread_mm = 5.0", "thred_mm = 0.3", "key_mm = true"])
def test_a_damaged_file_is_refused_by_name(easyholdstrap_home, text):
    (easyholdstrap_home / "fit.toml").write_text(text)
    with pytest.raises(Refused, match="fit.toml"):
        load_fit()


def test_a_place_that_cannot_be_written_is_refused_by_name(monkeypatch, tmp_path):
    (tmp_path / "taken").write_text("a file, not a folder")
    monkeypatch.setenv("EASYHOLDSTRAP_HOME", str(tmp_path / "taken"))
    with pytest.raises(Refused, match="taken/fit.toml"):
        save_fit(Fit())


@pytest.mark.parametrize("name, low, high", [("thread_mm", 0.1, 0.8), ("teeth_mm", 0.0, 0.5),
                                             ("key_mm", 0.1, 1.0), ("handle_mm", 0.2, 0.6)])
def test_a_clearance_outside_its_range_is_refused_by_name(name, low, high):
    Fit(**{name: low}), Fit(**{name: high})
    for value in (low - 0.01, high + 0.01, float("nan")):
        with pytest.raises(Refused, match=name):
            Fit(**{name: value})
