"""Check the released launch scripts against the parameters actually passed."""

from pathlib import Path
import re
import shlex
import unittest


ROOT = Path(__file__).resolve().parents[1]


class AuctionLauncherTests(unittest.TestCase):
    def test_default_launcher_uses_main_entry_and_released_port(self):
        text = (ROOT / "scripts" / "run_default.sh").read_text().replace("\\\n", " ")
        match = re.search(r"python main\.py\s+(.*)", text)
        self.assertIsNotNone(match, "run_default.sh must invoke `python main.py`")
        tokens = shlex.split("python main.py " + match.group(1))
        self.assertEqual(tokens[:2], ["python", "main.py"])
        flags = tokens[2:-1]  # drop the trailing "$@"
        self.assertEqual(len(flags) % 2, 0)
        arguments = dict(zip(flags[::2], flags[1::2]))
        self.assertEqual(arguments["--num_agents"], "2")
        self.assertEqual(arguments["--base_url"], "http://127.0.0.1:31559")

    def test_unused_protocol_modules_are_not_shipped(self):
        # Discussion protocols use the shared coordinator and main entrypoint.
        for name in ("GDP_agent_distance", "GDP_agent_confidence", "GDP_agent_round_robin"):
            with self.subTest(module=name):
                self.assertFalse((ROOT / "src" / f"{name}.py").exists())


if __name__ == "__main__":
    unittest.main()
