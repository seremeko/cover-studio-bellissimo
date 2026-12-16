import os
import shutil
import subprocess
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)

ffmpeg_dir = os.path.join(
    sys.prefix, "Lib", "site-packages", "static_ffmpeg", "bin", "win32"
)
if os.path.isdir(ffmpeg_dir):
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
elif shutil.which("ffmpeg"):
    ffmpeg_exe = shutil.which("ffmpeg")
    os.environ["PATH"] = os.path.dirname(ffmpeg_exe) + os.pathsep + os.environ.get("PATH", "")

# Using matched 3:01 Cantarella ~Grace Edition~ tracks:
# - Miku solo cover (3:01): https://www.youtube.com/watch?v=JnLl2yYHcME
# - Kaito solo version (3:01): https://www.youtube.com/watch?v=u07JyFJh85w
# - Off-vocal / Instrumental (3:01): https://www.youtube.com/watch?v=wKT8yq0Jgis
targets = [
    ("https://www.youtube.com/watch?v=JnLl2yYHcME", "miku_original.wav"),
    ("https://www.youtube.com/watch?v=u07JyFJh85w", "kaito_original.wav"),
    ("https://www.youtube.com/watch?v=wKT8yq0Jgis", "instrumental.wav"),
]

for url, out_file in targets:
    if os.path.exists(out_file):
        os.remove(out_file)
    print(f"\n--- Downloading Cantarella: {url} -> {out_file} ---", flush=True)
    base_name = os.path.splitext(out_file)[0]
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-x",
        "--audio-format", "wav",
        "-o",
        f"{base_name}.%(ext)s",
        url,
    ]
    subprocess.run(cmd, check=True)
    if os.path.exists(out_file):
        size_mb = os.path.getsize(out_file) / (1024 * 1024)
        print(f"SUCCESS: {out_file} ({size_mb:.2f} MB)", flush=True)
    else:
        print(f"ERROR: {out_file} not found after download!", flush=True)
        sys.exit(1)
