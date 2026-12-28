import io
import os
import subprocess
import sys
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from moment_miner import home
from moment_miner.cli import main


@pytest.fixture
def at_terminal(tmp_path, monkeypatch):
    """Somebody who types the given lines, on a computer without Moment Miner."""
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "me"))
    for name in ("APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path / "me/settings"))

    def types(*lines, there=True):
        stdin = io.StringIO("".join(f"{line}\n" for line in lines))
        stdin.isatty = lambda: there
        monkeypatch.setattr(sys, "stdin", stdin)
    return types


def test_the_first_start_asks_for_the_folder_and_the_next_one_does_not(tmp_path, at_terminal, capsys):
    folder = tmp_path / "drive" / "Meine Vidéos ö"
    at_terminal(f'"{folder}"')
    assert home.data_folder() == folder and folder.is_dir()
    assert "it works on another computer too" in capsys.readouterr().err
    at_terminal()
    assert home.data_folder() == folder
    assert not (tmp_path / "me/.mm_data").exists() and not list(folder.iterdir())


def test_enter_takes_the_programs_own_folder(tmp_path, at_terminal):
    at_terminal("")
    assert home.data_folder() == tmp_path / "me/.mm_data"
    assert home.choice_file().is_file()


def test_a_folder_that_cannot_be_written_is_asked_for_again(tmp_path, at_terminal, capsys):
    (tmp_path / "file").touch()
    at_terminal(tmp_path / "file" / "in", tmp_path / "good")
    assert home.data_folder() == tmp_path / "good"
    assert "cannot write to" in capsys.readouterr().err


def test_an_answer_that_names_no_folder_is_asked_for_again(tmp_path, at_terminal, capsys):
    at_terminal("~no-such-user/films", tmp_path / "good")
    assert home.data_folder() == tmp_path / "good"
    assert "begins with ~/" in capsys.readouterr().err


def test_an_answer_that_cannot_be_stored_ends_the_command(tmp_path, at_terminal, monkeypatch):
    def refuse(*_, **__):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(Path, "write_text", refuse)
    at_terminal(tmp_path / "good")
    with pytest.raises(click.ClickException, match="cannot store the answer"):
        home.data_folder()


def test_nobody_is_asked_without_a_terminal_or_with_a_folder_from_before(tmp_path, at_terminal):
    at_terminal(there=False)
    assert home.data_folder() == tmp_path / "me/.mm_data"
    (tmp_path / "me/.mm_data").mkdir(parents=True)
    at_terminal()
    assert home.data_folder() == tmp_path / "me/.mm_data"
    assert not home.choice_file().exists()


def test_a_picked_folder_that_is_away_ends_the_command_and_is_not_made_anew(tmp_path, at_terminal):
    folder = tmp_path / "drive"
    at_terminal(folder)
    home.data_folder()
    folder.rmdir()
    with pytest.raises(click.ClickException, match="Connect its drive"):
        home.data_folder()
    result = CliRunner().invoke(main, ["status"])
    assert result.exit_code == 1 and str(folder) in result.output
    assert CliRunner().invoke(main, ["help", "status"]).exit_code == 0
    assert CliRunner().invoke(main, ["--data-dir", str(tmp_path / "other"), "status"]).exit_code == 0
    assert not folder.exists()


def test_a_link_to_a_folder_that_is_away_is_not_replaced(tmp_path, at_terminal):
    pytest.importorskip("posix", reason="a link needs a special right on Windows")
    (tmp_path / "me").mkdir()
    (tmp_path / "me/.mm_data").symlink_to(tmp_path / "drive")
    at_terminal("")
    with pytest.raises(click.ClickException, match="Connect its drive"):
        home.data_folder()
    assert _with_make()[0] == 1
    (tmp_path / "drive").mkdir()
    assert _with_make()[:2] == (0, str(home.data_folder())) == (0, str(tmp_path / "me/.mm_data"))


def test_an_emptied_file_asks_again(tmp_path, at_terminal):
    at_terminal(tmp_path / "a")
    home.data_folder()
    home.choice_file().write_text("\n")
    at_terminal(tmp_path / "b")
    assert home.data_folder() == tmp_path / "b"


def test_a_mount_point_gets_a_folder_that_is_gone_without_its_drive(tmp_path, at_terminal, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda folder: Path(folder) == tmp_path / "drive")
    at_terminal(tmp_path / "drive")
    assert home.data_folder() == tmp_path / "drive/moment-miner"


def _with_make(ask=True):
    script = Path(__file__).parents[1] / "data-folder.sh"
    done = subprocess.run(["sh", str(script), *["ask"] * ask], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding="utf-8")
    return done.returncode, done.stdout.rstrip("\n"), done.stderr


def _typed_to_make(folder, *lines):
    pty = pytest.importorskip("pty", reason="make runs on Linux and Mac")
    script = Path(__file__).parents[1] / "data-folder.sh"
    keyboard, terminal = pty.openpty()
    try:
        os.write(keyboard, "".join(f"{line}\n" for line in lines).encode())
        done = subprocess.run(["sh", str(script), "ask"], stdin=terminal, capture_output=True,
                              text=True, encoding="utf-8", cwd=folder, timeout=60)
    finally:
        os.close(keyboard)
        os.close(terminal)
    return done.stdout.rstrip("\n"), done.stderr


@pytest.mark.parametrize("typed, taken", [
    ("~", "me"), ("~/Films", "me/Films"), ("", "me/.mm_data"), ("  ", "me/.mm_data"),
    ('""', "me/.mm_data")])
def test_make_takes_an_answer_as_the_program_does(tmp_path, at_terminal, typed, taken):
    assert _typed_to_make(tmp_path, typed)[0] == str(tmp_path / taken)
    home.choice_file().unlink()
    if (tmp_path / "me/.mm_data").exists():
        (tmp_path / "me/.mm_data").rmdir()
    at_terminal(typed)
    assert home.data_folder() == tmp_path / taken


def test_make_refuses_a_folder_that_its_commands_cannot_hold(tmp_path, at_terminal):
    refused = ["O'Brien", "USB(2)", "a&b", "a;id", "a$b", "a b", "a:b", "a*", "a\\nb", "a\\c"]
    folder, said = _typed_to_make(tmp_path, *refused, "~no-such-user", tmp_path / "Vidéos")
    assert folder == str(tmp_path / "Vidéos")
    assert said.count("make takes no folder") == len(refused) and "begins with ~/" in said
    assert {p.name for p in tmp_path.iterdir()} == {"me", "Vidéos"}
    # `mm` without Docker takes any name, and make reads the same file.
    (tmp_path / "a&b").mkdir()
    home.choice_file().write_text(f"{tmp_path}/a&b\n")
    code, _, said = _with_make()
    assert code == 1 and "DATA=" in said
    assert home.data_folder() == tmp_path / "a&b"


@pytest.mark.parametrize("written", ["{}", "{}\r\n", "\ufeff{}\n", "{} \n", '"{}"\n', "\n \n{}\n",
                                     "~/Vidéos\n"])
def test_make_reads_the_file_as_the_program_does(tmp_path, at_terminal, written):
    pytest.importorskip("posix", reason="make runs on Linux and Mac")
    folder = tmp_path / "me/Vidéos"
    folder.mkdir(parents=True)
    home.choice_file().parent.mkdir(parents=True)
    home.choice_file().write_bytes(written.format(folder).encode())
    assert _with_make()[:2] == (0, str(home.data_folder())) == (0, str(folder))
    folder.rmdir()
    assert _with_make()[0] == 1 and _with_make(ask=False)[:2] == (0, str(folder))
    home.choice_file().write_text("")
    assert _with_make()[:2] == (0, str(home.data_folder())) == (0, str(tmp_path / "me/.mm_data"))


def test_a_file_that_is_no_utf_8_is_named(tmp_path, at_terminal):
    at_terminal()
    home.choice_file().parent.mkdir(parents=True)
    home.choice_file().write_bytes(str(tmp_path).encode("utf-16"))
    with pytest.raises(click.ClickException, match="UTF-8"):
        home.data_folder()
