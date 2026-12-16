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

print(
    "Running Demucs vocal separation (--two-stems=vocals) "
    "on miku_original.wav and kaito_original.wav...",
    flush=True,
)
cmd = [
    sys.executable,
    "-m",
    "demucs",
    "--two-stems=vocals",
    "-n", "htdemucs",
    "miku_original.wav",
    "kaito_original.wav"
]
subprocess.run(cmd, check=True)

# Find extracted vocals and move to root
mapping = {
    "miku_original": "miku_vocals.wav",
    "kaito_original": "kaito_vocals.wav"
}

for src_folder, target_name in mapping.items():
    found = False
    for root, dirs, files in os.walk("separated"):
        if os.path.basename(root) == src_folder and "vocals.wav" in files:
            src_path = os.path.join(root, "vocals.wav")
            shutil.copy2(src_path, target_name)
            print(f"Copied {src_path} -> {target_name} ({os.path.getsize(target_name)/(1024*1024):.2f} MB)", flush=True)
            found = True
            break
    if not found:
        print(f"ERROR: Could not find vocals.wav for {src_folder}", flush=True)
        sys.exit(1)

print("FASE 2 completed successfully!", flush=True)
