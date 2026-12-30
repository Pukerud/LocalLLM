# Refresh the HostLLM menu image

The [README image](assets/hostllm-menu.png) uses the real Hive menu renderer with [example data](../tests/menu_render_fixture.py), not a live worker. From the repository root on Linux:

```bash
preview=$(mktemp -d)
python3 -B tests/menu_render_fixture.py --preview \
  | python3 -B docs/tools/render_menu_preview.py > "$preview/hostllm-menu.html"
```

Open the HTML locally in Chromium and capture the full `#capture` element at 2× resolution. Check disk-first order, the download and low-space hints, storage controls, model numbers and borders for clipping, then replace `docs/assets/hostllm-menu.png`. Commit only the PNG, not the generated HTML.

For a read-only view of a prepared worker, use `./HostLLM.sh --show-menu` or add `--plain` for ASCII. No switch, chat request or service restart is needed.

[Documentation index](README.md)
