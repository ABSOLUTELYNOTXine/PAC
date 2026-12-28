import json
import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CYRILLIC = re.compile(r"[\u0400-\u04FF]")


class PACLocalizationTests(unittest.TestCase):
    def test_only_english_pac_locale_is_shipped(self):
        locale_directory = (
            REPOSITORY_ROOT / "src" / "main" / "resources" / "assets" / "pac" / "lang"
        )
        locale_files = sorted(path.name for path in locale_directory.glob("*.json"))
        self.assertEqual(["en_us.json"], locale_files)

        locale_data = json.loads((locale_directory / "en_us.json").read_text(encoding="utf-8"))
        self.assertTrue(locale_data)
        for key, value in locale_data.items():
            with self.subTest(key=key):
                self.assertIsInstance(value, str)
                self.assertIsNone(CYRILLIC.search(value))

    def test_live_pac_language_and_behavior_sources_contain_no_cyrillic(self):
        live_sources = (
            REPOSITORY_ROOT
            / "src"
            / "main"
            / "java"
            / "com"
            / "absolutelynotxine"
            / "pac"
            / "minecraft"
            / "PACBehaviorController.java",
            REPOSITORY_ROOT
            / "src"
            / "main"
            / "java"
            / "com"
            / "absolutelynotxine"
            / "pac"
            / "minecraft"
            / "PACSubjectEntity.java",
            REPOSITORY_ROOT
            / "src"
            / "main"
            / "java"
            / "com"
            / "absolutelynotxine"
            / "pac"
            / "minecraft"
            / "PACLanguageRuntime.java",
        )
        for source_path in live_sources:
            source = source_path.read_text(encoding="utf-8")
            with self.subTest(path=source_path.name):
                self.assertIsNone(CYRILLIC.search(source))


if __name__ == "__main__":
    unittest.main()
