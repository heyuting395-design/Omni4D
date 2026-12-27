# Upstream dependencies

Run `python thirdparty/install.py` from the repository root to fetch the
revisions in `sources.toml`. For offline use, supply repositories containing
both commits:

```bash
python thirdparty/install.py --4dcodebench-source /path/to/4DCodeBench --dreamrsi-source /path/to/dream-rsi
```

Existing installations are verified against their local `UPSTREAM.json`.
The installer reads committed files only. Both runtime directories are
excluded from Git. Dream-RSI retains its Apache-2.0 license. The pinned
4DCodeBench revision has no top-level license file.
