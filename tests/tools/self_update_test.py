#!/usr/bin/env python3
"""CPU-only tests for scripts/mbufo_self_update.sh against local repositories."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/mbufo_self_update.sh"
ENV = dict(os.environ, GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null",
           GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
           GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], env=ENV, check=True,
                          text=True, capture_output=True).stdout.strip()


@unittest.skipUnless(shutil.which("git") and Path("/proc/self/exe").exists(),
                     "needs git and Linux /proc")
class SelfUpdateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.github = self.tmp / "github"
        subprocess.run(["git", "init", "-q", "-b", "main", self.github], env=ENV, check=True)
        self.release("0.51.0", "mbufo-v0.51.0")
        self.release("1.9.5", "v1.9.5")
        # A newer tag outside main must be ignored.
        git(self.github, "checkout", "-q", "-b", "side")
        self.release("9.0.0", "v9.0.0")
        git(self.github, "checkout", "-q", "main")
        self.repo = self.tmp / "clone"
        subprocess.run(["git", "clone", "-q", self.github, self.repo], env=ENV, check=True)
        # cmake stand-in: the "build" is a copy of sleep.
        fake = self.tmp / "bin/cmake"
        fake.parent.mkdir()
        fake.write_text('#!/bin/sh\ncp "$(command -v sleep)" "$2/mbufo"\n')
        fake.chmod(0o755)

    def release(self, version, tag):
        (self.github / "version.txt").write_text(version + "\n")
        git(self.github, "add", "version.txt")
        git(self.github, "commit", "-q", "-m", version)
        git(self.github, "tag", tag)

    def update(self, exe_dir=None):
        exe = (exe_dir or self.repo / "build/release") / "mbufo"
        exe.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(shutil.which("sleep"), exe)
        server = subprocess.Popen([exe, "60"])
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        status = self.tmp / "status.json"
        subprocess.run(
            ["bash", SCRIPT, str(server.pid), self.repo, status, self.tmp / "log",
             self.tmp / "mapping.json"], timeout=60,
            env=dict(ENV, MBUFO_UPDATE_URL=str(self.github), HOME=str(self.tmp),
                     PATH=f"{self.tmp}/bin:{os.environ['PATH']}"))
        self.assertIsNone(server.poll(), "a hand-started server must keep running")
        return json.loads(status.read_text())

    def head(self):
        return git(self.repo, "rev-parse", "HEAD")

    def commit_locally(self, version):
        (self.repo / "version.txt").write_text(version + "\n")
        git(self.repo, "commit", "-q", "--allow-empty", "-am", "local")

    def test_plain_clone_updates_to_the_latest_release(self):
        self.release("1.9.6", "v1.9.6")
        status = self.update()
        self.assertEqual(self.head(), git(self.github, "rev-parse", "v1.9.6"))
        self.assertEqual(status["target_sha"], self.head())
        self.assertIn("v1.9.6 is built", status["error"])
        self.assertTrue((self.repo / "build/release/mbufo").is_file())

    def test_versioned_deployment_is_relinked(self):
        self.release("1.9.6", "v1.9.6")
        prod = self.tmp / "prod"
        self.update(prod)
        self.assertEqual(os.readlink(prod / "mbufo"), f"mbufo-v1.9.6-{self.head()[:8]}")

    def test_checkout_ahead_of_the_release_is_kept(self):
        self.commit_locally("1.9.5")
        before = self.head()
        self.assertEqual(self.update()["target_sha"], before)
        self.assertEqual(self.head(), before)

    def test_diverged_checkout_is_never_downgraded(self):
        self.commit_locally("2.0.0")
        before = self.head()
        self.release("1.9.6", "v1.9.6")
        self.assertIn("diverged", self.update()["error"])
        self.assertEqual(self.head(), before)

    def test_older_diverged_checkout_moves_to_the_release(self):
        self.commit_locally("1.9.5-local")
        self.release("1.9.6", "v1.9.6")
        self.update()
        self.assertEqual(self.head(), git(self.github, "rev-parse", "v1.9.6"))

    def test_uncommitted_changes_abort(self):
        self.release("1.9.6", "v1.9.6")
        before = self.head()
        (self.repo / "version.txt").write_text("edited\n")
        self.assertIn("dirty", self.update()["error"])
        self.assertEqual(self.head(), before)


if __name__ == "__main__":
    unittest.main()
