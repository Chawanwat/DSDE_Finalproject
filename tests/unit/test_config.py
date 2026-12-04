from bkk_cctv.config import ROOT, load_config


def test_paths_resolve_under_root():
    cfg = load_config()
    for name, p in cfg["paths"].items():
        if name == "raw_images":  # may point outside the repo via RAW_IMAGES_DIR (.env)
            continue
        assert ROOT in p.parents
