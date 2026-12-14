import subprocess


def test_installed():
    assert "1.0.0" in subprocess.check_output(["layoutmind", "--version"], text=True)
