from pathlib import Path
import shutil
import json

dir = Path('/media/ball4916/backup_4tb/pulse2')

selection_file = Path('./sync_figures_manual_selection_renamed.json').resolve()
with open(selection_file, 'r') as f:
	selection = json.load(f)

selection = [s[0] for s in selection]
selection = set(selection)
print(len(selection))

counter = 0
for subdir in dir.glob('201*'):
	if not subdir.is_dir():
		continue

	if subdir.name not in selection:
		shutil.rmtree(subdir)
		counter += 1

print(counter)
