from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pr_check import check, smoke_blocks


HEAD = "1234567890abcdef"
BODY = "**Tested**\nSynthetic fixtures\n**Not tested**\nRetail titles\n**AI use**\nNone\n"


def changed(path, binary=False):
    return (path, "modified", binary, lambda: 10)


class CliInputTests(unittest.TestCase):
    def test_utf8_bom_in_file_list_preserves_first_runtime_path(self):
        checker = Path(__file__).with_name("pr_check.py")
        with tempfile.TemporaryDirectory() as tmp:
            body = Path(tmp) / "body.md"
            files = Path(tmp) / "files.tsv"
            body.write_text(BODY, encoding="utf-8")
            command = [sys.executable, str(checker), "--local", "--head", HEAD,
                       "--body", str(body), "--files", str(files)]
            row = "crates/xcl/src/lib.rs\tmodified\tfalse\tunused\n"
            files.write_text(row, encoding="utf-8")
            plain = subprocess.run(command, capture_output=True, text=True)
            files.write_text(row, encoding="utf-8-sig")
            bom = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(1, plain.returncode)
        self.assertEqual(2, plain.stdout.count("**Regression run**"))
        self.assertEqual((plain.returncode, plain.stdout), (bom.returncode, bom.stdout))


class TestOnlyApprovalTests(unittest.TestCase):
    def test_runtime_path_requires_smoke_until_approved(self):
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        problems = check(BODY, HEAD, files, lambda _: False)
        self.assertEqual(2, len(problems))
        self.assertTrue(all("Regression run" in problem for problem in problems))
        self.assertEqual([], check(BODY, HEAD, files, lambda _: False, test_only=True))

    def test_approval_keeps_description_and_asset_checks(self):
        files = [
            changed("crates/xcl/src/hle/d3d12x/vram.rs"),
            changed("assets/content.rpf"),
            changed("notes/attachment.txt", binary=True),
        ]
        body = "**Tested**\nSynthetic fixtures\n**AI use**\nQwen\n"
        problems = check(body, HEAD, files, lambda _: False, test_only=True)
        self.assertEqual(4, len(problems))
        for reason in ("Not tested", "AI use", "content.rpf", "attachment.txt"):
            self.assertTrue(any(reason in problem for problem in problems), problems)

    def test_runtime_build_inputs_require_smoke_until_approved(self):
        for path in ("crates/xcl/data/stubdb.toml", "crates/xcl/build.rs", "crates/xcl/Cargo.toml",
                     "Cargo.toml", "Cargo.lock"):
            with self.subTest(path=path):
                problems = check(BODY, HEAD, [changed(path)], lambda _: False)
                self.assertEqual(2, len(problems))
                self.assertTrue(all("Regression run" in problem for problem in problems))
                self.assertEqual([], check(BODY, HEAD, [changed(path)], lambda _: False, test_only=True))
        for path in ("tests/testtitle/Cargo.toml", "tests/testgamedll/build.rs", "crates/xcl/tests/data/x.toml"):
            with self.subTest(path=path):
                self.assertEqual([], check(BODY, HEAD, [changed(path)], lambda _: False))

    def test_test_paths_do_not_need_approval(self):
        files = [changed("crates/xcl/tests/integration.rs"), changed("crates/xcl/src/gpu/recomp/tests.rs")]
        self.assertEqual([], check(BODY, HEAD, files, lambda _: False))


class BannedModelTests(unittest.TestCase):
    def ai_use(self, line):
        body = BODY.replace("**AI use**\nNone\n", "**AI use**\n" + line + "\n")
        return check(body, HEAD, [changed("README.md")], lambda _: True)

    def test_family_names_of_small_and_open_weight_models_are_refused(self):
        for model in ("CodeLlama 34B", "TinyLlama", "Codestral 22B", "Devstral Small", "QwQ-32B",
                      "Phi 4", "Magistral", "Ministral 8B", "CodeQwen1.5"):
            with self.subTest(model=model):
                problems = self.ai_use("- Cline with " + model + ", wrote the code")
                self.assertEqual(1, len(problems), problems)
                self.assertIn("does not accept", problems[0])

    def test_frontier_models_and_ordinary_words_pass(self):
        for line in ("- Claude Code with Claude Opus 5.5", "- Claude Code with Claude Sonnet 5.5",
                     "- GPT-6", "- Gemini 4", "- Codex", "- Phil 2 checked the alphabet and graph 3"):
            with self.subTest(line=line):
                self.assertEqual([], self.ai_use(line))


class SmokeBlockTests(unittest.TestCase):
    def test_main_baseline_must_have_no_uncommitted_changes(self):
        baseline = "xcl-smoke v1\ncommit: 1111111aaaa{}\ntitle: G\nseconds: 60\n"
        head = "xcl-smoke v1\ncommit: 1234567890\ntitle: G\nseconds: 60\n"
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        is_main_ancestor = lambda sha: sha == "1111111aaaa"

        dirty = baseline.format(" (uncommitted changes)")
        problems = check(BODY + dirty + head, HEAD, files, is_main_ancestor)
        self.assertEqual(1, len(problems), problems)
        self.assertIn("clean checkout of main", problems[0])

        clean = baseline.format("")
        self.assertEqual([], check(BODY + dirty + clean + head, HEAD, files, is_main_ancestor))

    def test_two_blocks_in_one_fence_are_two_blocks(self):
        run = "title: G\nseconds: 60\nframes shown: 100\ndevice removals: 0\ncrashes: 0\n"
        body = ("```\nxcl-smoke v1\ncommit: 1111111aaaa\n" + run + "\n"
                "xcl-smoke v1\ncommit: 1234567890\n" + run + "```\n")
        blocks = smoke_blocks(body)
        self.assertEqual(["1111111aaaa", "1234567890"], [b["commit"] for b in blocks])
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        self.assertEqual([], check(BODY + body, HEAD, files, lambda sha: sha == "1111111aaaa"))

    def test_blocks_in_separate_fences_stay_separate(self):
        body = ("```\nxcl-smoke v1\ncommit: 1111111aaaa\ntitle: G\n```\ntext\n"
                "```\nxcl-smoke v1\ncommit: 1234567890\ntitle: G\n```\n")
        self.assertEqual(["1111111aaaa", "1234567890"], [b["commit"] for b in smoke_blocks(body)])

    def test_smoke_header_in_title_does_not_end_block(self):
        run = "title: Lab xcl-smoke v1\nseconds: 60\nframes shown: 100\n"
        self.assertEqual([], self.smoke_problems(run, run))

    def smoke_problems(self, main_run, pr_run):
        body = ("```\nxcl-smoke v1\ncommit: 1111111aaaa\n" + main_run + "```\n"
                "```\nxcl-smoke v1\ncommit: 1234567890\n" + pr_run + "```\n")
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        return check(BODY + body, HEAD, files, lambda sha: sha == "1111111aaaa")

    def test_blocks_with_only_commit_lines_fail(self):
        problems = self.smoke_problems("", "")
        for field in ("title", "seconds", "frames shown"):
            for run in ("the PR's", "the main"):
                self.assertTrue(any(p.startswith(run) and f"no `{field}` line" in p for p in problems), problems)

    def test_non_numeric_frames_shown_fails(self):
        run = "title: G\nseconds: 60\ndevice removals: 0\ncrashes: 0\n"
        problems = self.smoke_problems(run + "frames shown: 100\n", run + "frames shown: many\n")
        self.assertIn("the PR's regression run (`xcl-smoke` block of commit 1234567890) "
                      "has a non-numeric `frames shown`: many", problems)

    def test_both_runs_with_zero_frames_fail(self):
        baseline = "title: G\nseconds: 60\ndevice removals: 0\ncrashes: 0\n"
        problems = self.smoke_problems(
            baseline + "frames shown: 0 (PresentX 0)\n",
            baseline + "frames shown: 0 (PresentX 0)\n",
        )
        self.assertEqual(
            ["both regression runs show zero frames; rerun them with a title that presents frames"],
            problems,
        )

    def test_zero_baseline_allows_a_pr_that_presents_frames(self):
        baseline = "title: G\nseconds: 60\ndevice removals: 0\ncrashes: 0\n"
        self.assertEqual([], self.smoke_problems(
            baseline + "frames shown: 0\n",
            baseline + "frames shown: 100\n",
        ))


class LocalMainRefTests(unittest.TestCase):
    def test_local_check_uses_requested_main_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                                                "-c", "commit.gpgSign=false", *args], cwd=tmp, text=True).strip()

            git("init", "--quiet")
            git("commit", "--quiet", "--allow-empty", "-m", "Fork main")
            git("update-ref", "refs/remotes/origin/main", "HEAD")
            git("commit", "--quiet", "--allow-empty", "-m", "Upstream main")
            git("update-ref", "refs/remotes/upstream/main", "HEAD")
            base = git("rev-parse", "HEAD")

            body = Path(tmp) / "body.md"
            files = Path(tmp) / "files.tsv"
            run = ("title: G\nseconds: 60\nexit: 0x0\nframes shown: 100\n"
                   "device removals: 0\ncrashes: 0\npeak commit: 4000 MB\n")
            body.write_text(BODY + "".join(f"```\nxcl-smoke v1\ncommit: {sha}\n{run}```\n"
                                           for sha in (base, HEAD)), encoding="utf-8")
            files.write_text("crates/xcl/src/lib.rs\tmodified\tfalse\tunused\n", encoding="utf-8")
            script = Path(__file__).resolve().with_name("pr_check.py")
            command = [sys.executable, str(script), "--body", str(body), "--head", HEAD, "--files", str(files), "--local"]

            default = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(1, default.returncode, default.stderr)
            self.assertIn("made on a commit of main", default.stdout)

            upstream = subprocess.run([*command, "--main-ref", "upstream/main"], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(0, upstream.returncode, upstream.stdout + upstream.stderr)
            self.assertIn("description ok", upstream.stdout)


class SmokeBlockCommitTests(unittest.TestCase):
    """Which `xcl-smoke` block counts as the run on the PR's head commit."""

    HEAD = "1234567890abcdef1234567890abcdef12345678"
    MAIN = "feedfacefeedfacefeedfacefeedfacefeedface"
    NEEDS_HEAD = "needs an `xcl-smoke` block made on this PR's head commit"

    def problems(self, commit):
        block = ("```\nxcl-smoke v1\ncommit: {}\ntitle: t\nseconds: 60\nframes shown: 100\n"
                 "peak commit: 100 MB\ndevice removals: 0\ncrashes: 0\nexit: ok\n```\n")
        body = BODY + "**Regression run**\n" + block.format(self.MAIN) + block.format(commit)
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        return check(body, self.HEAD, files, lambda sha: sha == self.MAIN)

    def test_a_block_on_the_head_commit_is_the_prs_run(self):
        for commit in (self.HEAD, self.HEAD[:7], self.HEAD[:12]):
            self.assertEqual([], self.problems(commit), commit)

    def test_a_short_first_word_names_no_commit(self):
        # The whole value was measured, but only its first word compared: "1 some other"
        # passed as a run on any head that starts with 1.
        for commit in ("1 some other", "12 not a hash", "123456", "123456 (uncommitted changes)"):
            problems = self.problems(commit)
            self.assertEqual(1, len(problems), (commit, problems))
            self.assertIn(self.NEEDS_HEAD, problems[0])

    def test_another_commit_is_not_the_prs_run(self):
        problems = self.problems("abcdef0123456")
        self.assertEqual(1, len(problems), problems)
        self.assertIn(self.NEEDS_HEAD, problems[0])

    def test_uncommitted_changes_are_refused(self):
        problems = self.problems(self.HEAD[:12] + " (uncommitted changes)")
        self.assertEqual(1, len(problems), problems)
        self.assertIn(self.NEEDS_HEAD, problems[0])


class TemplatePlaceholderTests(unittest.TestCase):
    def test_untouched_pr_template_fails_all_required_sections(self):
        template = Path(__file__).resolve().parent.parent / ".github" / "pull_request_template.md"
        body = template.read_text(encoding="utf-8")
        problems = check(body, HEAD, [changed("README.md")], lambda _: True)
        self.assertEqual(
            [
                "the **Tested** section is missing or empty",
                "the **Not tested** section is missing or empty",
                "the **AI use** section is missing or empty",
            ],
            problems,
        )

    def test_untouched_contributing_outline_fails_all_required_sections(self):
        contributing = Path(__file__).resolve().parent.parent / "CONTRIBUTING.md"
        text = contributing.read_text(encoding="utf-8")
        body = text.split("### PR description", 1)[1].split("```markdown\n", 1)[1].split("```", 1)[0]
        problems = check(body, HEAD, [changed("README.md")], lambda _: True)
        self.assertEqual(
            [
                "the **Tested** section is missing or empty",
                "the **Not tested** section is missing or empty",
                "the **AI use** section is missing or empty",
            ],
            problems,
        )

    def test_filled_template_with_comments_and_real_lines_passes(self):
        body = (
            "**Tested**\n"
            "<!-- comment only does not count, real line below does -->\n"
            "- hardware (GPU + driver, CPU), Rust version, debug / release: RTX 3070 Ti, Rust 1.88.0\n"
            "- `cargo test --workspace -- --test-threads=4`: N passed, N failed, N ignored (SKIPPED GPU tests: …)\n"
            "**Not tested**\n"
            "- AMD GPUs\n"
            "**AI use**\n"
            "- none\n"
        )
        self.assertEqual([], check(body, HEAD, [changed("README.md")], lambda _: True))

    def test_bare_bullets_and_html_comments_only_fail(self):
        body = "**Tested**\n<!-- todo -->\n-\n**Not tested**\n*\n**AI use**\n  -  \n"
        problems = check(body, HEAD, [changed("README.md")], lambda _: True)
        self.assertEqual(3, len(problems))


class SmokeComparisonTests(unittest.TestCase):
    def test_clean_baseline_enforces_memory_growth_limit(self):
        main_block = (
            "```\nxcl-smoke v1\ncommit: 1111111aaaa\ntitle: G\nseconds: 60\n"
            "exit: 0x0\nframes shown: 1000 (PresentX 1000)\ndevice removals: 0\ncrashes: 0\npeak commit: 100 MB\n```\n"
        )
        pr_ok = (
            "```\nxcl-smoke v1\ncommit: 1234567890\ntitle: G\nseconds: 60\n"
            "exit: 0x0\nframes shown: 1000 (PresentX 1000)\ndevice removals: 0\ncrashes: 0\npeak commit: 125 MB\n```\n"
        )
        pr_regress = (
            "```\nxcl-smoke v1\ncommit: 1234567890\ntitle: G\nseconds: 60\n"
            "exit: 0x0\nframes shown: 1000 (PresentX 1000)\ndevice removals: 0\ncrashes: 0\npeak commit: 126 MB\n```\n"
        )
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        self.assertEqual([], check(BODY + main_block + pr_ok, HEAD, files, lambda sha: sha == "1111111aaaa"))
        problems = check(BODY + main_block + pr_regress, HEAD, files, lambda sha: sha == "1111111aaaa")
        self.assertEqual(["the PR's run commits much more memory than main's (126 MB against 100 MB)"], problems)

    def test_crashed_baseline_skips_memory_growth_limit(self):
        crashed_main_blocks = [
            "```\nxcl-smoke v1\ncommit: 1111111aaaa\ntitle: G\nseconds: 60\n"
            "exit: 0x887a0001\nframes shown: none logged (the run did not reach its end)\n"
            "device removals: 0\ncrashes: 1\npeak commit: 100 MB\n```\n",
            "```\nxcl-smoke v1\ncommit: 1111111aaaa\ntitle: G\nseconds: 60\n"
            "exit: 0x887a0005\nframes shown: none logged (the run did not reach its end)\n"
            "device removals: 1\ncrashes: 0\npeak commit: 100 MB\n```\n",
            "```\nxcl-smoke v1\ncommit: 1111111aaaa\ntitle: G\nseconds: 60\n"
            "exit: 0x0\nframes shown: none logged (the run did not reach its end)\n"
            "device removals: 0\ncrashes: 0\npeak commit: 100 MB\n```\n",
            "```\nxcl-smoke v1\ncommit: 1111111aaaa\ntitle: G\nseconds: 60\n"
            "exit: 0xc0000005\nframes shown: 50 (PresentX 50)\n"
            "device removals: 0\ncrashes: 0\npeak commit: 100 MB\n```\n",
        ]
        pr_block = (
            "```\nxcl-smoke v1\ncommit: 1234567890\ntitle: G\nseconds: 60\n"
            "exit: 0x0\nframes shown: 3000 (PresentX 3000)\ndevice removals: 0\ncrashes: 0\npeak commit: 250 MB\n```\n"
        )
        files = [changed("crates/xcl/src/hle/d3d12x/vram.rs")]
        for main_block in crashed_main_blocks:
            with self.subTest(main=main_block.splitlines()[6]):
                self.assertEqual([], check(BODY + main_block + pr_block, HEAD, files, lambda sha: sha == "1111111aaaa"))


if __name__ == "__main__":
    unittest.main()
