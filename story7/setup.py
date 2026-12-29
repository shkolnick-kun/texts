#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Setup script for sigrokfusion.

Builds gettext translations and installs them into ``share/locale`` so that
``_find_localedir()`` can find them under ``sys.prefix``.
"""

import os
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py


HERE = os.path.dirname(os.path.abspath(__file__))
LOCALE_SRC = os.path.join(HERE, 'locale')
LOCALE_BUILD = os.path.join(HERE, 'build', 'locale')


def build_translations():
    """Compile all ``locale/*.po`` into ``build/locale/<lang>/LC_MESSAGES/*.mo``.

    Returns:
        List of ``(lang, mo_path)`` tuples. Empty if ``msgfmt`` is missing
        or there are no ``.po`` files.
    """
    if not os.path.isdir(LOCALE_SRC):
        return []
    po_files = sorted(
        f for f in os.listdir(LOCALE_SRC) if f.endswith('.po'))
    if not po_files:
        return []

    try:
        subprocess.check_call(['msgfmt', '--version'],
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        print("Warning: msgfmt not found; translations will not be built.",
              file=sys.stderr)
        return []

    result = []
    for po in po_files:
        lang = po[:-3]
        out_dir = os.path.join(LOCALE_BUILD, lang, 'LC_MESSAGES')
        os.makedirs(out_dir, exist_ok=True)
        mo_path = os.path.join(out_dir, 'sigrokfusion.mo')
        subprocess.check_call([
            'msgfmt', '-c', '-o', mo_path,
            os.path.join(LOCALE_SRC, po),
        ])
        result.append((lang, mo_path))
    return result


class BuildPyWithTranslations(build_py):
    """``build_py`` subclass that compiles translations first."""

    def run(self):
        build_translations()
        super().run()


def get_data_files():
    """Return ``data_files`` entries for compiled translations."""
    entries = []
    if not os.path.isdir(LOCALE_BUILD):
        return entries
    for lang in sorted(os.listdir(LOCALE_BUILD)):
        mo = os.path.join(LOCALE_BUILD, lang, 'LC_MESSAGES', 'sigrokfusion.mo')
        if os.path.isfile(mo):
            entries.append((
                f'share/locale/{lang}/LC_MESSAGES',
                [mo],
            ))
    return entries


# Compile translations before computing data_files, so that .mo files
# are present when get_data_files() is called.
build_translations()

setup(
    cmdclass={'build_py': BuildPyWithTranslations},
    data_files=get_data_files(),
)
