import importlib
from pathlib import Path

import pytest


@pytest.fixture
def short_name(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "dashboard"))
    return importlib.import_module("core.names").short_name


@pytest.mark.parametrize(("full", "short"), [
    ("Footbridge in front of Makro on Narathiwas Road", "Makro, Narathiwas Rd"),
    ("Footbridge near Big C Extra Entrance to Soi Lat Phrao 7 on Lat Phrao Road",
     "Big C Extra, Lat Phrao Rd"),
    ("Near the police box on Rama 4 Road (Inbound)", "Rama 4 Rd"),
    ("Chan-Sathu Pradit Intersection Intersection", "Chan-Sathu Pradit Intersection"),
    ("17/5000 Ratchada-Ratchaphruek Intersection", "Ratchada-Ratchaphruek Intersection"),
    ("Near Thanachart Bank Public Company Limited,Branch Bang Khunphrom on Sam Sen Road",
     "Thanachart Bank, Sam Sen Rd"),
    ("In front of Sai Panya School, Krung Kasem Road", "Sai Panya School, Krung Kasem Rd"),
    ("Saphan Daeng Intersection", "Saphan Daeng Intersection"),
    ("TF-KS-01-วงเวียนใหญ่", "วงเวียนใหญ่"),
    (None, ""),
])
def test_short_name_keeps_the_place_only(short_name, full, short):
    assert short_name(full) == short
