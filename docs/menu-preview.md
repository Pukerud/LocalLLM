# Refresh the HostLLM menu image

The image at `docs/assets/hostllm-menu.png` is a color capture from the actual read-only menu, displayed in a simple terminal frame. It is a snapshot, not a status monitor. Create it on a prepared worker as the normal operator, from the repository root:

```bash
preview=$(mktemp -d)
env -u NO_COLOR TERM=xterm-256color LANG=C.UTF-8 \
  script -qec 'stty cols 84 rows 28; exec ./HostLLM.sh --show-menu' /dev/null \
  > "$preview/hostllm-menu.ansi"
python3 docs/tools/render_menu_preview.py < "$preview/hostllm-menu.ansi" \
  > "$preview/hostllm-menu.html"
```

Open the HTML locally in Chromium. Capture the full `#capture` element as a PNG at 2× resolution (for example, use **Capture node screenshot** in DevTools). Review the image for clipping and private information, then replace `docs/assets/hostllm-menu.png`. Commit the image, not the raw terminal capture. No profile selection, model request, or service restart is needed.

[Documentation index](README.md)
