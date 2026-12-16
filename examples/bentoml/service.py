"""Local CPU transcription backed by the FunASR HTTP server."""
from pathlib import Path

import bentoml
from starlette.applications import Starlette

api = Starlette()
image = (
    bentoml.images.Image(python_version="3.12", lock_python_packages=False)
    .system_packages("ffmpeg", "libsndfile1")
    .requirements_file(str(Path(__file__).with_name("requirements.txt")))
)


@bentoml.service(
    name="fun-asr-nano",
    image=image,
    workers=1,
    labels={"platforms": "linux", "aliases": "latest"},
    resources={"cpu": 4},
    traffic={"timeout": 120, "concurrency": 1},
)
@bentoml.asgi_app(api)
class NanoASR:
    def __init__(self):
        from funasr.bin._server_app import create_app

        api.mount("/", create_app(preload_model="fun-asr-nano", hub="hf", device="cpu"))
