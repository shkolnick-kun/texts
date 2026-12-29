# sigrokfusion

Sigrok data fusion tool — merge several Sigrok/PulseView (`.srzip`) files
with time alignment by an anchor (splice point).

## Installation

```bash
pip install .
```

For development (editable install):

```bash
pip install -e .
./build-locale.sh all
```

## Usage

```bash
sigrokfusion
```

or 

```bash
python3 -m sigrokfusion
```

## Translations

Translations are built with gettext. To update them:
```bash
./build-locale.sh all
```

Languages: English (default), Russian.

## License

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

See the `COPYING` file for the full license text.

