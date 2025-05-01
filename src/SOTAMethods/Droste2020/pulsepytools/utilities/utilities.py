import collections
from itertools import repeat
import time
from pathlib import Path
import re
import sys


def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse


_single = _ntuple(1)
_pair = _ntuple(2)
_triple = _ntuple(3)
_quadruple = _ntuple(4)


class Timer:
    def __init__(self, name='', verbose=True):
        self.name = name
        self.verbose = verbose
        self.since = time.time()
        if name and self.verbose:
            print(name + ' ...')

    def finish(self):
        time_elapsed = time.time() - self.since
        if self.verbose:
            print('{} completed in {:.0f}m {:.0f}s'.format(
                self.name, time_elapsed // 60, time_elapsed % 60))
        return time_elapsed


def to_path(directory):
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError('{} does not exist'.format(str(directory)))
    return directory


def ga_to_days(string):
    matches = re.match(r'\D?(\d+)\D(\d)\D?', string)
    if matches is None:
        raise ValueError(f'Cannot extract GA from string {string}.')
    groups = matches.groups()
    return int(groups[0]) * 7 + int(groups[1])

def printProgressBar (
        iteration, total, prefix='', suffix='', decimals=1, length=80,
        fill='█', printEnd="\r"):
    """
    Call in a loop to create terminal progress bar
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    print('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix), end=printEnd)
    # Print New Line on Complete
    if iteration == total:
        print()
    sys.stdout.flush()
