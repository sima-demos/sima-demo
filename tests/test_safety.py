"""The guarded delete. No test here deletes anything: refusals run on plain strings or against a
stub remover that only records its calls, and the symlink cases call `check_delete_path` alone."""

import shlex

import pytest

from sima_demo.safety import (
    UnsafeDelete,
    board_delete_command,
    check_board_path,
    check_delete_path,
    check_delete_root,
    check_home,
    guarded_delete,
)

HOME = "/nonexistent-sima-demo-test/home/ann"
ROOT = "/nonexistent-sima-demo-test/checkout/.demo"
BOARD_HOME = "/home/sima"
BOARD_ROOT = "/home/sima/sima-demo/hand-pose"


class Recorder:
    """A remover that only records the paths it was given."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, path: str) -> None:
        self.calls.append(path)


REFUSED_PATHS = [
    "",
    None,
    "/",
    "//",
    "~",
    "~/x",
    "$HOME",
    ".",
    "..",
    "./x",
    "a/b",
    ".demo/a",
    ROOT,
    ROOT + "/",
    ROOT + "/.",
    ROOT + "//./",
    ROOT + "/..",
    ROOT + "/../x",
    ROOT + "/a/../../x",
    ROOT + "/a/..",
    ROOT + "-other/a",
    "/nonexistent-sima-demo-test/checkout",
    "/nonexistent-sima-demo-test/elsewhere/a",
    HOME,
    "/home",
    ROOT + "/a\0b",
]

REFUSED_ROOTS = [
    "",
    None,
    "/",
    "//",
    "/.",
    "/./",
    "~",
    "~/x",
    "$HOME",
    "$HOME/x",
    ".",
    "..",
    "relative/root",
    "/srv",
    "/srv/",
    "/home",
    HOME,
    HOME + "/",
    HOME + "/.",
    "/nonexistent-sima-demo-test/home",  # contains the home folder
    "/nonexistent-sima-demo-test/home/ann/../x",
    "/nonexistent-sima-demo-test/x\0",
]


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_refused_paths(path):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        check_delete_path(path, ROOT, home=HOME)


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_refused_roots(root):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        check_delete_path(f"{root}/a/b", root, home=HOME)


@pytest.mark.parametrize("home", ["", None, "~", "relative/home"])
def test_a_home_that_is_not_an_absolute_path_refuses_everything(home):
    with pytest.raises(UnsafeDelete, match="home folder"):
        check_delete_path(ROOT + "/a", ROOT, home=home)


def test_home_of_slash_still_allows_a_deep_root():
    assert check_delete_path(ROOT + "/a", ROOT, home="/") == ROOT + "/a"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (ROOT + "/a/b", ROOT + "/a/b"),
        (ROOT + "/a", ROOT + "/a"),
        (ROOT + "/a/b/", ROOT + "/a/b"),
        (ROOT + "//a/./b", ROOT + "/a/b"),
        (ROOT + "/~", ROOT + "/~"),
        (ROOT + "/a b/it's", ROOT + "/a b/it's"),
    ],
)
def test_accepted_paths_come_back_normalised(path, expected):
    assert check_delete_path(path, ROOT, home=HOME) == expected


def test_root_is_compared_normalised():
    assert check_delete_path(ROOT + "/a", ROOT + "//./", home=HOME) == ROOT + "/a"


def test_check_delete_root_takes_homes_as_a_sequence_not_a_string():
    with pytest.raises(TypeError, match="not one string"):
        check_delete_root(ROOT, homes=HOME)


def test_check_delete_root():
    assert check_delete_root("/data//demos/", homes=()) == "/data/demos"
    assert check_delete_root(BOARD_ROOT, homes=[BOARD_HOME]) == BOARD_ROOT
    for root in REFUSED_ROOTS:
        with pytest.raises(UnsafeDelete):
            check_delete_root(root, homes=[HOME])


def test_the_message_names_the_path_and_the_reason():
    with pytest.raises(UnsafeDelete, match=r"'/elsewhere/a'.*not strictly inside"):
        check_delete_path("/elsewhere/a", ROOT, home=HOME)


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_guarded_delete_never_calls_the_remover_for_a_refused_path(path):
    remover = Recorder()
    with pytest.raises(UnsafeDelete):
        guarded_delete(path, ROOT, remover, home=HOME)
    assert remover.calls == []


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_guarded_delete_never_calls_the_remover_for_a_refused_root(root):
    remover = Recorder()
    with pytest.raises(UnsafeDelete):
        guarded_delete(f"{root}/a/b", root, remover, home=HOME)
    assert remover.calls == []


def test_guarded_delete_passes_the_normalised_path_once():
    remover = Recorder()
    guarded_delete(ROOT + "//a/./b/", ROOT, remover, home=HOME)
    assert remover.calls == [ROOT + "/a/b"]


# Symlinks: real objects in a fresh tmp_path, checked with check_delete_path only (no remover).


@pytest.fixture
def tree(tmp_path):
    """root/ with a real folder, a symlinked folder, a symlinked file and a dangling symlink."""
    root = tmp_path / "checkout" / ".demo"
    (root / "real" / "sub").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "sub").mkdir(parents=True)
    (elsewhere / "file").write_text("keep")
    (root / "linked-dir").symlink_to(elsewhere, target_is_directory=True)
    (root / "linked-file").symlink_to(elsewhere / "file")
    (root / "dangling").symlink_to(tmp_path / "missing")
    return root


@pytest.mark.parametrize("name", ["linked-dir", "linked-dir/", "linked-file", "dangling"])
def test_a_symlink_target_is_refused(tree, tmp_path, name):
    with pytest.raises(UnsafeDelete, match="is a symlink"):
        check_delete_path(f"{tree}/{name}", str(tree), home=str(tmp_path / "home"))


def test_a_path_below_a_symlinked_folder_is_refused(tree, tmp_path):
    with pytest.raises(UnsafeDelete, match="linked-dir' is a symlink"):
        check_delete_path(f"{tree}/linked-dir/sub", str(tree), home=str(tmp_path / "home"))


def test_a_symlinked_root_is_refused(tree, tmp_path):
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(tree, target_is_directory=True)
    with pytest.raises(UnsafeDelete, match="linked-root' is a symlink"):
        check_delete_path(f"{linked_root}/real", str(linked_root), home=str(tmp_path / "home"))


def test_a_root_that_resolves_to_the_home_folder_is_refused(tmp_path):
    home = tmp_path / "users" / "ann"
    (home / "x").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "users", target_is_directory=True)
    root = tmp_path / "alias" / "ann"  # not itself a symlink, but resolves to the home folder
    with pytest.raises(UnsafeDelete, match="is or contains"):
        check_delete_path(f"{root}/x", str(root), home=str(home))


def test_a_home_given_through_a_symlink_still_protects_the_real_home(tmp_path):
    real_home = tmp_path / "var" / "home" / "ann"
    (real_home / "x").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "var" / "home", target_is_directory=True)
    with pytest.raises(UnsafeDelete, match="is or contains"):
        check_delete_path(f"{real_home}/x", str(real_home), home=str(tmp_path / "home" / "ann"))


def test_a_real_folder_inside_the_tree_is_accepted(tree, tmp_path):
    path = f"{tree}/real/sub"
    assert check_delete_path(path, str(tree), home=str(tmp_path / "home")) == path


# The board-side command: tested as a string, never run.

BOARD_PATH = BOARD_ROOT + "/app"


def test_board_delete_command_is_exactly_this():
    p, d = BOARD_PATH, BOARD_ROOT

    def refuse(reason):
        message = shlex.quote(f"sima-demo: refusing to delete {p} on the board: {reason}")
        return f"printf '%s\\n' {message} >&2; false"

    assert board_delete_command(p, d, home=BOARD_HOME) == (
        f"if [ ! -e {p} ] && [ ! -L {p} ]; then true; "
        f'elif [ ! -L {p} ] && [ "$(CDPATH= cd -P {d} 2>/dev/null && pwd -P)" = {d} ] '
        f'&& case "$HOME" in /*) true;; *) false;; esac; then '
        f'case "$HOME/" in {p}/*) {refuse("it is or contains $HOME")};; '
        f'*) case "$(CDPATH= cd -P "$HOME" 2>/dev/null && pwd -P)/" in '
        f"{p}/*) {refuse('it is or contains $HOME')};; "
        f"/?*/) rm -rf -- {p};; "
        f"*) {refuse('$HOME does not resolve to a folder below /')};; esac;; esac; "
        f"else {refuse('it or a folder above it is a symlink, or $HOME is not absolute')}; fi"
    )


def test_board_delete_command_reaches_rm_only_after_every_check_succeeded():
    command = board_delete_command(BOARD_PATH, BOARD_ROOT, home=BOARD_HOME)
    assert command.count("rm ") == 1
    before_rm = command[: command.index("rm -rf")]
    # rm sits in the branch of the one positive `elif ... && ...; then`, never after an `else`:
    # a test that errors (exit status 2) makes its condition false and leads to a refusal.
    assert "else" not in before_rm.replace("elif", "")
    checks = before_rm[before_rm.index("elif ") : before_rm.index("; then case")]
    assert checks.count("&&") == 3  # two join the three tests, one is inside $(cd ... && pwd)
    assert f"[ ! -L {BOARD_PATH} ]" in checks
    assert f'"$(CDPATH= cd -P {BOARD_ROOT} 2>/dev/null && pwd -P)" = {BOARD_ROOT}' in checks
    assert 'case "$HOME" in /*) true;; *) false;; esac' in checks  # only an absolute $HOME
    # Every cd runs without CDPATH, which could make it print the folder into the comparison.
    assert command.count("cd -P") == command.count("CDPATH= cd -P") == 2
    # $HOME, given and resolved, is compared before rm; an unresolvable one is refused.
    assert before_rm.index('case "$HOME/" in') < before_rm.index('"$(CDPATH= cd -P "$HOME"')
    assert command.index("rm -rf") < command.index("$HOME does not resolve")
    assert command.count("; false") == 4


def test_board_delete_command_quotes_every_path():
    path = BOARD_ROOT + "/it's a $(dir)"
    command = board_delete_command(path, BOARD_ROOT, home=BOARD_HOME)
    quoted = shlex.quote(path)
    assert f"[ ! -L {quoted} ]" in command
    assert f"rm -rf -- {quoted};;" in command
    assert f'case "$HOME/" in {quoted}/*)' in command
    assert "rm -rf -- " + path not in command
    tokens = shlex.split(command)
    assert tokens[tokens.index("-L") + 1] == path


def test_board_delete_command_normalises_the_path():
    command = board_delete_command(BOARD_ROOT + "//app/./", BOARD_ROOT + "/", home=BOARD_HOME)
    assert command == board_delete_command(BOARD_PATH, BOARD_ROOT, home=BOARD_HOME)


@pytest.mark.parametrize(
    ("path", "root", "home"),
    [
        ("/usr", "/", BOARD_HOME),
        ("/etc/x", "/etc", BOARD_HOME),
        ("/home/sima/x", "/home/sima", BOARD_HOME),  # the board home as root
        ("/home/sima/x", "/home/sima/", BOARD_HOME),
        ("/home/sima/sima-demo/x", "/home", BOARD_HOME),
        ("/data/users/sima/x", "/data/users", "/data/users/sima"),  # a root above the home
        (BOARD_ROOT, BOARD_ROOT, BOARD_HOME),
        (BOARD_ROOT + "/", BOARD_ROOT, BOARD_HOME),
        (BOARD_ROOT + "/../app", BOARD_ROOT, BOARD_HOME),
        ("/elsewhere/app", BOARD_ROOT, BOARD_HOME),
        ("app", BOARD_ROOT, BOARD_HOME),
        ("", BOARD_ROOT, BOARD_HOME),
        (BOARD_PATH, BOARD_ROOT, ""),
        (BOARD_PATH, BOARD_ROOT, "~"),
    ],
)
def test_board_delete_command_refuses(path, root, home):
    with pytest.raises(UnsafeDelete, match="refusing to delete"):
        board_delete_command(path, root, home=home)


@pytest.mark.parametrize("path", REFUSED_PATHS)
def test_board_delete_command_refuses_what_check_delete_path_refuses(path):
    with pytest.raises(UnsafeDelete):
        board_delete_command(path, ROOT, home=HOME)


@pytest.mark.parametrize("root", REFUSED_ROOTS)
def test_board_delete_command_refuses_the_roots_check_delete_path_refuses(root):
    with pytest.raises(UnsafeDelete):
        board_delete_command(f"{root}/a/b", root, home=HOME)


def test_check_home_normalises_an_absolute_home():
    assert check_home("/home//sima/./") == "/home/sima"
    assert check_home("/") == "/"


@pytest.mark.parametrize("home", ["", "sima", "~", "/home/../root", "/home/sima\0", None])
def test_check_home_refuses_what_the_root_checks_could_not_compare(home):
    with pytest.raises(UnsafeDelete, match="home folder"):
        check_home(home)


def test_check_board_path_normalises_what_board_delete_command_accepts():
    assert check_board_path(f"{BOARD_ROOT}//a/./b/", BOARD_ROOT, home=BOARD_HOME) == (
        f"{BOARD_ROOT}/a/b"
    )


@pytest.mark.parametrize(
    ("path", "root"),
    [
        (BOARD_ROOT, BOARD_ROOT),
        ("/elsewhere/x", BOARD_ROOT),
        (f"{BOARD_ROOT}/../x", BOARD_ROOT),
        ("", BOARD_ROOT),
        (f"{BOARD_HOME}/x", BOARD_HOME),
    ],
)
def test_check_board_path_refuses_what_board_delete_command_refuses(path, root):
    with pytest.raises(UnsafeDelete):
        check_board_path(path, root, home=BOARD_HOME)
    with pytest.raises(UnsafeDelete):
        board_delete_command(path, root, home=BOARD_HOME)
