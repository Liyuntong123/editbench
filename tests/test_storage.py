import subprocess

from editbench.storage import git_state


def test_git_state_content_hash_detects_local_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    module = repo / "module.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "module.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)

    first = git_state(repo)
    module.write_text("VALUE = 2\n", encoding="utf-8")
    second = git_state(repo)

    assert first["revision"] == second["revision"]
    assert first["content_sha256"] != second["content_sha256"]
