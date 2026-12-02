"""Execute the public Python guide without a CLI/Web process."""

import importlib.util
from pathlib import Path
import re
import sys
from typing import get_type_hints
import unittest
from unittest.mock import patch


GUIDE = Path(__file__).resolve().parents[1] / "docs" / "python-api.md"


def _examples():
    return re.findall(r"^\x60\x60\x60python\n(.*?)^\x60\x60\x60", GUIDE.read_text(encoding="utf-8"), re.M | re.S)


class PublicPythonAPITest(unittest.TestCase):
    def _example(self, number):
        examples = _examples()
        self.assertEqual(len(examples), 6)
        exec(compile(examples[number], str(GUIDE), "exec"), {"__name__": "__main__"})

    def test_base_guide_and_runtime_annotation(self):
        self._example(1)
        from lnl_toolbox.noise.pdl import PartTransitionEstimator

        self.assertIn("features", get_type_hints(PartTransitionEstimator.estimate))
        if importlib.util.find_spec("torch") is None:
            from lnl_toolbox.catalog import load_papers, load_recipe_config, recipe_by_id
            from lnl_toolbox import losses

            self.assertEqual(len(load_papers()), 26)
            self.assertIn("data", load_recipe_config(recipe_by_id("importance-reweighting-binary-smoke")))
            self.assertNotIn("torch", sys.modules)
            with self.assertRaisesRegex(ImportError, r"lnl-toolbox\[train\]") as context:
                losses.GeneralizedCrossEntropyLoss
            self.assertIsInstance(context.exception.__cause__, ModuleNotFoundError)
            self.assertEqual(context.exception.__cause__.name, "torch")

    def test_missing_torch_hint_does_not_mask_internal_error(self):
        from lnl_toolbox._optional import require_torch

        for missing in ("torch._C", "some_internal_dependency"):
            error = ModuleNotFoundError(missing, name=missing)
            with patch("lnl_toolbox._optional.import_module", side_effect=error):
                with self.assertRaises(ModuleNotFoundError) as context:
                    require_torch()
            self.assertIs(context.exception, error)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
    def test_train_guide(self):
        for number in (0, 2, 3, 4, 5):
            with self.subTest(example=number):
                self._example(number)


if __name__ == "__main__":
    unittest.main()
