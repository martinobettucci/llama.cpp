"""Create deterministic spoken-word and single-color video cases using FFmpeg with Flite."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
cases = []
with tempfile.TemporaryDirectory() as folder:
    for medium in ["audio", "video"]:
        for color in ["red", "blue"]:
            if medium == "audio":
                path = Path(folder) / (color + ".wav")
                source = f"flite=text='The color is {color}.':voice=slt"
                encoding = ["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"]
                question = "Which color does the speaker name?"
            else:
                path = Path(folder) / (color + ".mp4")
                source = f"color=c={color}:s=64x64:r=2:d=1"
                encoding = ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-threads", "1"]
                question = "What is the color of the video frames?"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", source, *encoding, str(path)], check=True)
            request = {"media": {"type": medium, "data": base64.b64encode(path.read_bytes()).decode()},
                       "questions": {"q": {"type": "choice", "instructions": question,
                                           "criteria": {"red": "red", "blue": "blue"}}}}
            cases.append({"id": medium + "/" + color, "suite": medium + "-color",
                          "target": color, "request": request})
args.output.write_text("".join(json.dumps(case) + "\n" for case in cases))
