"""Regression tests for generic internal_source build provenance."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE_ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("git_log", str(SOURCE_ROOT / "package/git_commit/git_log.py"))
git_log = importlib.util.module_from_spec(spec)
spec.loader.exec_module(git_log)


class GitLogTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent = self.root / "parent repo"
        self.workspace = self.parent / "workspace"
        self.workspace.mkdir(parents=True)
        self.init_repo(self.parent, "parent")
        self.init_repo(self.workspace, "workspace")
        (self.workspace / "bazel").mkdir()
        shutil.copyfile(str(SOURCE_ROOT / "bazel/workspace_status.sh"),
                        str(self.workspace / "bazel/workspace_status.sh"))
        (self.workspace / "open_source").mkdir()
        self.stub = self.workspace / "internal_source"
        self.stub.symlink_to(".")

    def git(self, repo, *args):
        return subprocess.check_output(["git", "-C", str(repo)] + list(args),
            stderr=subprocess.DEVNULL, universal_newlines=True).strip()

    def init_repo(self, repo, name):
        self.git(repo, "init")
        self.git(repo, "remote", "add", "origin", "https://example.invalid/" + name)
        self.commit(repo, name)
        self.git(repo, "branch", "-M", "main")

    def commit(self, repo, message):
        self.git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "commit", "--allow-empty", "-m", message)

    def status(self, overrides=None, with_host=True):
        env = os.environ.copy()
        env.pop("KVCM_GIT_BRANCH", None)
        env.pop("KVCM_STUB_GIT_BRANCH", None)
        env.update(overrides or {})
        command = ["bash", "bazel/workspace_status.sh"]
        if with_host:
            command.append(str(self.stub))
        text = subprocess.check_output(command,
            cwd=str(self.workspace), universal_newlines=True, env=env)
        return dict(line.split(" ", 1) for line in text.splitlines())

    def test_default_stub_records_workspace_without_duplicate_history(self):
        status = self.status()
        for suffix in ("COMMIT", "COMMIT_FULL", "REPO", "BRANCH"):
            self.assertEqual(status["STABLE_GIT_" + suffix], status["STABLE_STUB_GIT_" + suffix])
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertEqual(output.count("commit " + status["STABLE_GIT_COMMIT_FULL"]), 1)
        self.assertNotIn("=== internal_source (branch:", output)
        self.assertNotIn("https://example.invalid/parent", output)

    def test_separate_stub_uses_stamped_revisions_and_git_file(self):
        git_dir = self.root / "workspace.git"
        shutil.move(str(self.workspace / ".git"), str(git_dir))
        (self.workspace / ".git").write_text("gitdir: {}\n".format(git_dir))
        self.stub.unlink()
        self.stub.symlink_to("..")
        status = self.status()
        expected = self.git(self.parent, "rev-parse", "HEAD")
        self.assertEqual(status["STABLE_STUB_GIT_COMMIT_FULL"], expected)
        self.commit(self.parent, "later parent change")
        self.commit(self.workspace, "later workspace change")
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertIn("commit " + status["STABLE_GIT_COMMIT_FULL"], output)
        self.assertIn("commit " + expected, output)
        self.assertIn("=== internal_source (branch:", output)
        self.assertNotIn("later parent change", output)
        self.assertNotIn("later workspace change", output)
        self.stub.unlink()
        self.stub.symlink_to(self.parent)
        self.assertEqual(self.status()["STABLE_STUB_GIT_COMMIT_FULL"], self.git(self.parent, "rev-parse", "HEAD"))

    def test_worktree_with_different_revision_keeps_both_histories(self):
        worktree = self.root / "worktree"
        earlier = self.git(self.workspace, "rev-parse", "HEAD")
        self.commit(self.workspace, "second revision")
        self.git(self.workspace, "worktree", "add", "--detach", str(worktree), earlier)
        self.stub.unlink()
        self.stub.symlink_to(worktree)
        self.git(self.workspace, "config", "log.decorate", "full")
        status = self.status()
        for pretty in ("medium", "oneline"):
            with self.subTest(pretty=pretty):
                self.git(self.workspace, "config", "format.pretty", pretty)
                output = git_log.generate(self.workspace, status, self.stub)
                self.assertIn("=== internal_source (branch:", output)
                stub_history = output.split("=== internal_source (branch: detached HEAD) ===", 1)[1].strip()
                self.assertEqual(stub_history, self.git(worktree, "log", "-10", earlier))

    def test_standalone_does_not_discover_parent_checkout(self):
        self.stub.unlink()
        (self.parent / ".internal_bazelrc").touch()
        status = self.status(with_host=False)
        self.assertEqual(status["STABLE_STUB_GIT_COMMIT_FULL"], "unknown")
        output = git_log.generate(self.workspace, status)
        self.assertNotIn("=== internal_source (branch:", output)
        self.assertNotIn(self.git(self.parent, "rev-parse", "HEAD"), output)

    def test_missing_stub_does_not_fall_back_to_workspace(self):
        self.stub.unlink()
        status = self.status()
        self.assertEqual(status["STABLE_STUB_GIT_COMMIT_FULL"], "unknown")
        self.assertNotIn("=== internal_source (branch:", git_log.generate(self.workspace, status, self.stub))

    def test_checkout_url_credentials_are_removed_from_both_repositories(self):
        self.stub.unlink()
        self.stub.symlink_to("..")
        for userinfo in ("user:fake-secret", "fake-token", "user:p@ss"):
            with self.subTest(userinfo=userinfo):
                for repo, name in ((self.workspace, "workspace"), (self.parent, "parent")):
                    self.git(repo, "remote", "set-url", "origin",
                             "https://{}@example.invalid/{}.git".format(userinfo, name))
                status = self.status()
                self.assertEqual(status["STABLE_GIT_REPO"], "https://example.invalid/workspace.git")
                self.assertEqual(status["STABLE_STUB_GIT_REPO"], "https://example.invalid/parent.git")
                output = git_log.generate(self.workspace, status, self.stub)
                self.assertNotIn(userinfo, output)
                self.assertNotIn("STABLE_STUB_GIT_", output)

    def test_other_repository_url_forms(self):
        for remote, expected in (
            ("ssh://git@example.invalid/team/repo.git", "ssh://example.invalid/team/repo.git"),
            ("git@example.invalid:team/repo.git", "git@example.invalid:team/repo.git"),
            ("https://example.invalid/repo@ref.git", "https://example.invalid/repo@ref.git"),
        ):
            with self.subTest(remote=remote):
                self.git(self.workspace, "remote", "set-url", "origin", remote)
                status = self.status()
                self.assertEqual(status["STABLE_GIT_REPO"], expected)
                self.assertEqual(status["STABLE_STUB_GIT_REPO"], expected)

    def test_stub_without_origin_keeps_commit_history(self):
        self.stub.unlink()
        self.stub.symlink_to("..")
        self.git(self.parent, "remote", "remove", "origin")
        status = self.status()
        self.assertEqual(status["STABLE_STUB_GIT_REPO"], "unknown")
        self.assertIn("commit " + status["STABLE_STUB_GIT_COMMIT_FULL"],
                      git_log.generate(self.workspace, status, self.stub))

    def test_real_submodule_repository(self):
        self.stub.unlink()
        self.git(self.workspace, "-c", "protocol.file.allow=always", "submodule", "add",
                 str(self.parent), "internal_source")
        self.assertIn(".git/modules/", (self.stub / ".git").read_text())
        status = self.status()
        self.assertEqual(status["STABLE_STUB_GIT_COMMIT_FULL"], self.git(self.parent, "rev-parse", "HEAD"))
        self.assertEqual(git_log.repository_id(self.stub), (self.workspace / ".git/modules/internal_source").resolve())
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertIn("=== internal_source (branch:", output)
        self.assertIn("commit " + status["STABLE_STUB_GIT_COMMIT_FULL"], output)

    def test_separate_repositories_with_same_sha_keep_both_histories(self):
        clone = self.root / "clone"
        self.git(self.workspace, "clone", "--no-local", str(self.workspace), str(clone))
        self.stub.unlink()
        self.stub.symlink_to(clone)
        status = self.status()
        self.assertEqual(status["STABLE_GIT_COMMIT_FULL"], status["STABLE_STUB_GIT_COMMIT_FULL"])
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertIn("=== internal_source (branch:", output)
        self.assertEqual(output.count("commit " + status["STABLE_GIT_COMMIT_FULL"]), 2)

    def test_named_branches_are_stamped_independently(self):
        self.stub.unlink()
        self.stub.symlink_to("..")
        self.git(self.workspace, "checkout", "-b", "feature/log-branches")
        self.git(self.parent, "checkout", "-b", "release/backend")
        status = self.status()
        self.assertEqual(status["STABLE_GIT_BRANCH"], "feature/log-branches")
        self.assertEqual(status["STABLE_STUB_GIT_BRANCH"], "release/backend")
        self.git(self.workspace, "checkout", "main")
        self.git(self.parent, "checkout", "main")
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertTrue(output.startswith("=== workspace (branch: feature/log-branches) ===\n"))
        self.assertIn("=== internal_source (branch: release/backend) ===", output)

    def test_detached_head_does_not_guess_a_containing_branch(self):
        self.stub.unlink()
        self.stub.symlink_to("..")
        self.git(self.workspace, "checkout", "--detach", "HEAD")
        self.git(self.parent, "checkout", "--detach", "HEAD")
        status = self.status()
        self.assertEqual(status["STABLE_GIT_BRANCH"], "detached HEAD")
        self.assertEqual(status["STABLE_STUB_GIT_BRANCH"], "detached HEAD")
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertTrue(output.startswith("=== workspace (branch: detached HEAD) ===\n"))
        self.assertIn("=== internal_source (branch: detached HEAD) ===", output)

    def test_explicit_ci_branches_override_detached_head_per_repository(self):
        self.stub.unlink()
        self.stub.symlink_to("..")
        self.git(self.workspace, "checkout", "--detach", "HEAD")
        self.git(self.parent, "checkout", "--detach", "HEAD")
        status = self.status({"KVCM_GIT_BRANCH": "feature/ci", "KVCM_STUB_GIT_BRANCH": "release/ci"})
        self.assertEqual(status["STABLE_GIT_BRANCH"], "feature/ci")
        self.assertEqual(status["STABLE_STUB_GIT_BRANCH"], "release/ci")
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertIn("=== workspace (branch: feature/ci) ===", output)
        self.assertIn("=== internal_source (branch: release/ci) ===", output)
        self.assertNotIn("STABLE_STUB_", output)
        status = self.status({"KVCM_GIT_BRANCH": "feature/ci"})
        self.assertEqual(status["STABLE_STUB_GIT_BRANCH"], "detached HEAD")

    def test_missing_branch_status_uses_unknown(self):
        status = self.status()
        del status["STABLE_GIT_BRANCH"]
        output = git_log.generate(self.workspace, status, self.stub)
        self.assertTrue(output.startswith("=== workspace (branch: unknown) ===\n"))

    def test_source_archive_without_git(self):
        shutil.rmtree(str(self.parent / ".git"))
        shutil.rmtree(str(self.workspace / ".git"))
        status = self.status()
        self.assertEqual(status["STABLE_GIT_BRANCH"], "unknown")
        self.assertEqual(status["STABLE_STUB_GIT_BRANCH"], "unknown")
        self.assertEqual(status["STABLE_GIT_COMMIT_FULL"], "unknown")
        self.assertEqual(status["STABLE_STUB_GIT_COMMIT_FULL"], "unknown")
        warning = io.StringIO()
        with contextlib.redirect_stderr(warning):
            output = git_log.generate(self.workspace, status, self.stub)
        self.assertIn("Git history unavailable", output)
        self.assertIn("WARNING: Git history unavailable", warning.getvalue())
        self.assertIn("WARNING: internal_source revision unavailable", warning.getvalue())

    def test_nested_source_archive_does_not_inherit_host_revision(self):
        shutil.rmtree(str(self.workspace / ".git"))
        self.stub.unlink()
        self.stub.symlink_to("..")
        status = self.status({"KVCM_GIT_BRANCH": "must-not-be-stamped"})
        for suffix in ("COMMIT", "COMMIT_FULL", "REPO", "BRANCH"):
            self.assertEqual(status["STABLE_GIT_" + suffix], "unknown")
        self.assertEqual(status["STABLE_STUB_GIT_COMMIT_FULL"], self.git(self.parent, "rev-parse", "HEAD"))

    def test_host_subdirectory_is_not_a_checkout(self):
        self.stub.unlink()
        self.stub.symlink_to("open_source")
        status = self.status()
        for suffix in ("COMMIT", "COMMIT_FULL", "REPO", "BRANCH"):
            self.assertEqual(status["STABLE_STUB_GIT_" + suffix], "unknown")
        self.assertEqual(status["STABLE_GIT_COMMIT_FULL"], self.git(self.workspace, "rev-parse", "HEAD"))


if __name__ == "__main__":
    unittest.main()
