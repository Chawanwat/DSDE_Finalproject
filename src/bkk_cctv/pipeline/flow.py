"""End-to-end pipeline orchestrated with Prefect.

Order: ingest -> clean -> detect -> data_prep -> external data -> build_features.
External sources are only downloaded when their file is missing (or with
refresh_external=True), so a re-run does not hit Open-Meteo / Google / Overpass again:
  weather   data/external/weather.parquet    (Open-Meteo, network)
  holidays  data/external/holidays.parquet   (Google Calendar iCal, network)
  osm roads data/reference/camera_roads.csv  (in git; rebuilt offline from
                                              data/external/osm_roads.json if missing)

Run:  python -m bkk_cctv.pipeline.flow
"""
from prefect import flow, task

from bkk_cctv.analysis import data_prep
from bkk_cctv.analysis.build_features import build_features
from bkk_cctv.clean.quality_checks import run_quality_checks
from bkk_cctv.config import load_config
from bkk_cctv.detect.vehicle_detection import run_detection
from bkk_cctv.ingest.build_manifest import build_manifest
from bkk_cctv.ingest.download_images import download_images
from bkk_cctv.log import get_logger

log = get_logger("pipeline")


@task
def ingest(skip_download: bool):
    if not skip_download:
        download_images()
    build_manifest()


@task
def clean():
    run_quality_checks()


@task
def detect():
    run_detection()


@task
def prep():
    # must follow detect: build_features refuses prep_flags whose paths differ
    data_prep.main()


@task
def external(refresh: bool):
    from bkk_cctv.scrape import holidays, osm_roads, weather

    p = load_config()["paths"]
    for name, mod in (("weather", weather), ("holidays", holidays)):
        path = p["external"] / f"{name}.parquet"
        if refresh or not path.exists():
            mod.save(mod.fetch())
        else:
            log.info(f"{path.name} exists, not downloading again")
    if refresh or not (p["reference"] / "camera_roads.csv").exists():
        osm_roads.main(offline=not refresh and (p["external"] / "osm_roads.json").exists())


@task
def features():
    build_features()


@flow(name="bangkok-cctv-pipeline")
def pipeline(skip_download: bool = True, refresh_external: bool = False):
    ingest(skip_download)
    clean()
    detect()
    prep()
    external(refresh_external)
    features()


if __name__ == "__main__":
    pipeline()
