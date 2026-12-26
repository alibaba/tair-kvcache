"""Tests for bazel/gen_distribution_profile.py and start_server.sh --dump-config integration."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


GENERATOR = Path(sys.argv[1]).resolve()
DEFAULT_PROFILE = Path(sys.argv[2]).resolve()
START_SERVER_SCRIPT = Path(sys.argv[3]).resolve()


def run_generator(profile_path, out_path):
    return subprocess.run(
        [sys.executable, str(GENERATOR), "--input", str(profile_path), "--output", str(out_path)],
        capture_output=True,
        text=True,
    )


class DistributionProfileGeneratorTest(unittest.TestCase):
    def test_default_profile_generates_expected_cpp(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cpp_out = tmp_path / "profile.h"

            res_cpp = run_generator(DEFAULT_PROFILE, cpp_out)
            self.assertEqual(0, res_cpp.returncode, res_cpp.stderr)
            cpp_text = cpp_out.read_text(encoding="utf-8")
            self.assertIn('kProductName = "KVCM";', cpp_text)
            self.assertIn('kShortName = "kvcm";', cpp_text)
            self.assertIn('kConfigPrefix = "kvcm";', cpp_text)
            self.assertIn('kEnvPrefix = "KVCM";', cpp_text)
            self.assertIn('kDefaultMetricsPrefix = "kvcm";', cpp_text)
            self.assertIn("kUseDefaultBanner = true;", cpp_text)
            self.assertIn("namespace master {", cpp_text)
            self.assertIn("namespace server {", cpp_text)
            self.assertIn("namespace client {", cpp_text)
            self.assertIn('std::string_view("kvcm")', cpp_text)
            self.assertIn('std::string_view("kvcm.server")', cpp_text)
            self.assertIn('std::string_view("kvcm.client")', cpp_text)
            self.assertIn('kThreadNameMetaCq = "kvcm_meta_cq";', cpp_text)

    def test_custom_profile_derives_component_defaults_and_truncates_os_thread_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile = tmp_path / "custom.json"
            profile.write_text(
                json.dumps(
                    {
                        "product_name": "ACME_LONG",
                        "config_prefix": "acme",
                        "env_prefix": "ACME",
                        "default_metrics_prefix": "acme",
                        "banner": "",
                        "components": {
                            "master": {
                                "config_prefixes": ["acme.master"],
                                "default_metrics_prefix": "acme_master",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            cpp_out = tmp_path / "custom.h"
            res = run_generator(profile, cpp_out)
            self.assertEqual(0, res.returncode, res.stderr)
            text = cpp_out.read_text(encoding="utf-8")
            self.assertIn('kShortName = "acme_long";', text)
            self.assertIn('kConfigPrefix = "acme";', text)
            self.assertIn('kEnvPrefix = "ACME";', text)
            self.assertIn("kUseDefaultBanner = false;", text)
            self.assertIn('kBanner = "";', text)
            # Master derives display prefix and env_prefix from config_prefixes[0].
            self.assertIn('std::string_view("acme.master")', text)
            self.assertIn('kEnvPrefix = "ACME_MASTER";', text)
            self.assertIn('kDefaultMetricsPrefix = "acme_master";', text)
            # Omitted server/client components derive from top-level config_prefix.
            self.assertIn('std::string_view("acme.server")', text)
            self.assertIn('kEnvPrefix = "ACME_SERVER";', text)
            self.assertIn('std::string_view("acme.client")', text)
            self.assertIn('kEnvPrefix = "ACME_CLIENT";', text)
            # "acme_long_meta_cq" (17 chars) must truncate to 15 chars for Linux pthread_setname_np.
            self.assertIn('kThreadNameMetaCq = "acme_long_meta_";', text)

            # Non-ASCII UTF-8 bytes immediately followed by hex digits must not use ambiguous \x escapes.
            utf8_profile = tmp_path / "utf8.json"
            utf8_profile.write_text(json.dumps({"banner": "\u00e9ACME"}), encoding="utf-8")
            utf8_out = tmp_path / "utf8.h"
            res_utf8 = run_generator(utf8_profile, utf8_out)
            self.assertEqual(0, res_utf8.returncode, res_utf8.stderr)
            self.assertIn('kBanner = "\\303\\251ACME";', utf8_out.read_text(encoding="utf-8"))

    def test_invalid_profiles_are_rejected(self):
        invalid_cases = [
            {"unknown_field": "x"},
            {"config_prefix": "acme."},
            {"env_prefix": "lowercase"},
            {"short_name": "BadName"},
            {"default_metrics_prefix": "123bad"},
            {"banner": 42},
            {"components": "not_an_object"},
            {"components": {"unknown_role": {}}},
            {"components": {"master": {"unknown_field": "x"}}},
            {"components": {"master": {"config_prefixes": []}}},
            {"components": {"master": {"config_prefixes": ["acme.master", "acme.master"]}}},
            {"components": {"master": {"config_prefixes": ["acme.master."]}}},
            {"components": {"master": {"config_prefixes": ["acme.master"], "display_config_prefix": "acme"}}},
            {"components": {"server": {"env_prefix": "lowercase"}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for idx, payload in enumerate(invalid_cases):
                with self.subTest(payload=payload):
                    profile = tmp_path / f"bad_{idx}.json"
                    profile.write_text(json.dumps(payload), encoding="utf-8")
                    res = run_generator(profile, tmp_path / f"bad_{idx}.h")
                    self.assertNotEqual(0, res.returncode)


class StartServerDumpConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin_dir = self.root / "bin"
        self.etc_dir = self.root / "etc"
        self.bin_dir.mkdir()
        self.etc_dir.mkdir()
        self.script = self.bin_dir / "start_server.sh"
        shutil.copy2(START_SERVER_SCRIPT, self.script)
        self.default_conf = self.etc_dir / "default_server_config.conf"
        self.default_conf.write_text("kvcm.service.admin_http_port=6492\n", encoding="utf-8")

    def resolve_admin_url(self, args=None, env=None):
        cli_args = args or []
        cmd = [
            "bash",
            "-c",
            'source "$1"; set +x; BINARY="$2"; DEFAULT_SERVER_CONFIG="$3"; shift 3; resolve_admin_url "$@"',
            "bash",
            str(self.script),
            str(self.bin_dir / "kv_cache_manager_bin"),
            str(self.default_conf),
            *cli_args,
        ]
        run_env = {"PATH": "/usr/bin:/bin"}
        if env:
            run_env.update(env)
        return subprocess.run(cmd, env=run_env, capture_output=True, text=True, timeout=10)

    def test_resolve_admin_url_uses_binary_dump_config_when_available(self):
        args_log = self.root / "args.txt"
        stub = self.bin_dir / "kv_cache_manager_bin"
        stub.write_text(
            "#!/bin/bash\n"
            f'printf "%s\\n" "$@" > "{args_log}"\n'
            'echo "service.rpc_port=7381"\n'
            'echo "service.admin_http_port=7492"\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)

        res = self.resolve_admin_url(args=["-e", "acme.master.service.admin_http_port=7492"])
        self.assertEqual(0, res.returncode, res.stderr)
        self.assertEqual("http://127.0.0.1:7492", res.stdout.strip())
        recorded = args_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            [
                "--dump-config",
                "-c",
                str(self.default_conf),
                "-e",
                "acme.master.service.admin_http_port=7492",
            ],
            recorded,
        )

    def test_resolve_admin_url_propagates_dump_config_failure(self):
        stub = self.bin_dir / "kv_cache_manager_bin"
        stub.write_text("#!/bin/bash\necho 'Parse config failed.' >&2\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)

        res = self.resolve_admin_url()
        self.assertNotEqual(0, res.returncode)
        self.assertIn("failed to resolve config", res.stderr)

    def test_resolve_admin_url_falls_back_without_binary(self):
        res = self.resolve_admin_url(env={"kvcm_service_admin_http_port": "8492"})
        self.assertEqual(0, res.returncode, res.stderr)
        self.assertEqual("http://127.0.0.1:8492", res.stdout.strip())


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
