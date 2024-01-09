import subprocess, sys
def test_help():
    r = subprocess.run([sys.executable, "-m", "mdcast.cli", "--help"],
        capture_output=True, text=True,
        env={**__import__("os").environ, "PYTHONPATH": "mdcast_core"})
    assert r.returncode == 0
