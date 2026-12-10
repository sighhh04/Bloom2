"""Unavailable bloom estimates must not be selectable in either filter."""

import ast
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest


PAGE = Path(__file__).resolve().parents[1] / "3.change_over_time.py"


class BloomFilterTests(unittest.TestCase):
    def render_filters(self, species, region):
        # AppTest creates a fresh component registry for each run. Re-import the
        # component in that runtime, as happens when the real server starts.
        sys.modules.pop("available_select", None)
        app = AppTest.from_file(str(PAGE), default_timeout=60)
        app.session_state["shared_species"] = species
        app.session_state["shared_region"] = region
        app.run()
        self.assertFalse(app.exception)
        filters = {
            data["label"]: data
            for element in app.get("bidi_component")
            for data in [json.loads(element.proto.json)]
        }
        return app, filters

    def test_species_disabled_for_selected_region(self):
        _, filters = self.render_filters("common lilac", "Upper Midwest")
        disabled = {option["value"] for option in filters["Species"]["options"]
                    if option["disabled"]}
        self.assertEqual(disabled, {"American beech", "flowering dogwood"})
        self.assertEqual(len(filters["Species"]["options"]), 10)

    def test_region_disabled_for_selected_species(self):
        _, filters = self.render_filters("silver maple", "Northeast")
        disabled = {option["value"] for option in filters["Region"]["options"]
                    if option["disabled"]}
        self.assertEqual(disabled, {"Southeast"})

    def test_options_reenable_when_data_available(self):
        _, filters = self.render_filters("common lilac", "Ohio Valley")
        self.assertTrue(all(not option["disabled"] for option in filters["Species"]["options"]))

    def test_invalid_choice_from_another_page_falls_back_to_valid_estimate(self):
        app, filters = self.render_filters("flowering dogwood", "Upper Midwest")
        self.assertEqual(filters["Species"]["value"], "All species")
        self.assertEqual(app.session_state["shared_species"], "All species")

    def test_callback_rejects_unavailable_selection(self):
        source = ast.parse(PAGE.read_text())
        callback = next(node for node in source.body
                        if isinstance(node, ast.FunctionDef) and node.name == "_keep_available_choice")
        state = {"species_filter3": {"value": "flowering dogwood"},
                 "shared_species": "common lilac"}
        namespace = {"st": SimpleNamespace(session_state=state)}
        exec(compile(ast.Module(body=[callback], type_ignores=[]), str(PAGE), "exec"), namespace)
        change = namespace["_keep_available_choice"]
        change("species_filter3", "shared_species", ["common lilac", "silver maple"])
        self.assertEqual(state["shared_species"], "common lilac")
        state["species_filter3"]["value"] = "silver maple"
        change("species_filter3", "shared_species", ["common lilac", "silver maple"])
        self.assertEqual(state["shared_species"], "silver maple")


if __name__ == "__main__":
    unittest.main()
