# transfer_data.py
import subprocess
import os
import argparse

# ── PARSE ARGUMENTS ────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Transfer data to Vast.ai instance')
parser.add_argument('--local_data',  type=str, required=True,  help='Local path to data folder')
parser.add_argument('--remote_host', type=str, required=True,  help='Remote host e.g. root@123.45.67.89')
parser.add_argument('--remote_port', type=str, required=True,  help='Remote port e.g. 54321')
parser.add_argument('--remote_path', type=str, required=True,  help='Remote path e.g. /workspace/data/ALIGN_PhantomData')
args = parser.parse_args()

LOCAL_DATA  = args.local_data
REMOTE_HOST = args.remote_host
REMOTE_PORT = args.remote_port
REMOTE_PATH = args.remote_path
# ───────────────────────────────────────────────────────────────────

EXCLUDE_PREFIXES = (
    'depthvideo_',
    'irLeftvideo_',
    'irRightvideo_',
    'rgbvideo_',
    'usvideo_'
)

# Create remote directory first
subprocess.run([
    "ssh", "-p", REMOTE_PORT,
    REMOTE_HOST,
    f"mkdir -p {REMOTE_PATH}"
])

# Walk local directory and transfer file by file, skipping excluded files
for root, dirs, files in os.walk(LOCAL_DATA):
    # Get relative path from data root
    rel_root = os.path.relpath(root, LOCAL_DATA)
    remote_dir = f"{REMOTE_PATH}/{rel_root}".replace("\\", "/")

    # Create remote subdirectory
    subprocess.run([
        "ssh", "-p", REMOTE_PORT,
        REMOTE_HOST,
        f"mkdir -p {remote_dir}"
    ])

    for file in files:
        # Skip excluded files
        if file.startswith(EXCLUDE_PREFIXES):
            print(f"  SKIP  {file}")
            continue

        local_file  = os.path.join(root, file)
        remote_file = f"{remote_dir}/{file}"

        print(f"  SEND  {local_file}")
        subprocess.run([
            "scp", "-P", REMOTE_PORT,
            local_file,
            f"{REMOTE_HOST}:{remote_file}"
        ])

print("Transfer complete.")