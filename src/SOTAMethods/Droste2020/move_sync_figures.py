from pathlib import Path
import shutil


def rename_sync_figures():
    source_path = Path(
        '/local/ball4916/bdata/pulse2/local/all/sync_figures')
    destination_path = Path(
        '/local/ball4916/bdata/pulse2/local/all/sync_figures_renamed')

    # for file in reversed(sorted(list(source_path.glob('*.svg')))):
    for file in sorted(list(source_path.glob('*.svg'))):
        if not file.is_file():
            continue
        if len(file.name) != 50:
            continue
        new_file = destination_path / (file.stem[:-5] + '.svg')
        # if new_file.exists():
        #     continue
        shutil.copy2(file, new_file)


def rename_sync_figure_selection():

    source_path = Path(
        '/local/ball4916/bdata/pulse2/local/all/sync_figures_manual_selection')

    # for file in reversed(sorted(list(source_path.glob('*.svg')))):
    #     if not file.is_file():
    #         continue
    #     if len(file.name) != 50:
    #         continue
    #     new_file = source_path / (file.stem[:-5] + '.svg')
    #     if new_file.exists():
    #         file.unlink()
    #         continue
    #     shutil.move(file, new_file)

    destination_path = Path(
        '/local/ball4916/bdata/pulse2/local/all/sync_figures_manual_selection_renamed')

    for file in reversed(sorted(list(source_path.glob('*.svg')))):
        if not file.is_file():
            continue
        if len(file.name) != 50:
            continue
        new_file = destination_path / (file.stem[:-5] + '.svg')
        if new_file.exists():
            continue
        shutil.copy2(file, new_file)


if __name__ == "__main__":
    rename_sync_figures()
    # rename_sync_figure_selection()
